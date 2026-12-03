// Copyright (C) 2026 CRV Science Network (https://crvscience.com)
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://gnu.org>.

//! Citation Dynamics, Obsolescence & Integrity Cascade Audit:
//! - Price (1970) Price Index (`PI_5`: share of references `<= 5` years old)
//! - Burton & Kebler (1960) linearly interpolated Cited Half-Life (`T_{1/2}`)
//! - Garfield Immediacy Index (`I_0`: same-year citations per active paper)
//! - Egghe & Rousseau (2000) exponential aging rate (`lambda`) & implied decay half-life
//! - Ioannidis et al. (2019) author-overlap Self-Citation Rate (corpus & per-paper)
//! - Multi-Hop Retraction Contamination Cascade (1-hop direct, post-retraction & 2-3 hop reach)

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::analytics::{effective_record_citations, extract_paper_authors};
use crate::export::csv_escape;
use crate::models::{CorpusAnalytics, Discipline};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObsolescenceSummary {
    pub valid_citation_edges: usize,
    pub price_index_5yr_pct: f64,
    pub cited_half_life_years: f64,
    pub mean_citation_lag_years: f64,
    pub p90_citation_lag_years: f64,
    pub immediacy_index: f64,
    pub aging_decay_lambda: f64,
    pub exponential_half_life_years: f64,
    pub max_citation_lag_years: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DisciplineObsolescenceEntry {
    pub discipline_code: String,
    pub discipline_name: String,
    pub valid_citation_edges: usize,
    pub price_index_5yr_pct: f64,
    pub cited_half_life_years: f64,
    pub mean_citation_lag_years: f64,
    pub self_citation_rate_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfCitationPaperEntry {
    pub rank: usize,
    pub paper_id: String,
    pub short_cite: String,
    pub title: String,
    pub year: i32,
    pub in_degree: usize,
    pub incoming_self_citations: usize,
    pub self_citation_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfCitationSummary {
    pub total_edges_checked: usize,
    pub self_citation_edges: usize,
    pub corpus_self_citation_rate_pct: f64,
    pub papers_with_incoming_self_cites: usize,
    pub top_self_cited_papers: Vec<SelfCitationPaperEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContaminatedPaperEntry {
    pub rank: usize,
    pub paper_id: String,
    pub short_cite: String,
    pub title: String,
    pub year: i32,
    pub min_hop_distance: u8,
    pub direct_retracted_refs: usize,
    pub post_retraction_direct_refs: usize,
    pub effective_citations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetractionCascadeSummary {
    pub retracted_seed_count: usize,
    pub expression_of_concern_count: usize,
    pub direct_1hop_citing_papers: usize,
    pub post_retraction_1hop_edges: usize,
    pub secondary_2hop_papers: usize,
    pub tertiary_3hop_papers: usize,
    pub total_contaminated_reach: usize,
    pub contamination_rate_pct: f64,
    pub top_contaminated_papers: Vec<ContaminatedPaperEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CitationDynamicsReport {
    pub schema_version: String,
    pub horizon_year: i32,
    pub total_papers: usize,
    pub total_active_edges: usize,
    pub obsolescence: ObsolescenceSummary,
    pub disciplines: Vec<DisciplineObsolescenceEntry>,
    pub self_citations: SelfCitationSummary,
    pub retraction_cascade: RetractionCascadeSummary,
}

/// Normalize an extracted author string to a canonical lowercase surname token
/// for conservative author-overlap self-citation detection.
fn normalize_author_key(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c.is_whitespace() || c == '-' {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();
    let tokens: Vec<&str> = cleaned
        .split_whitespace()
        .filter(|t| t.len() >= 2 && !matches!(*t, "et" | "al" | "jr" | "sr" | "ii" | "iii"))
        .collect();
    if tokens.is_empty() {
        return None;
    }
    // In `extract_paper_authors`, names are typically "First Surname" or "F. Surname".
    // Use the last multi-char token as the surname key.
    tokens.last().map(|s| (*s).to_string())
}

/// Burton & Kebler (1960) linearly interpolated median (or quantile `q` in `[0, 1]`)
/// over a sorted non-negative integer citation lag vector.
fn interpolated_lag_quantile(sorted_lags: &[i32], q: f64) -> f64 {
    if sorted_lags.is_empty() {
        return 0.0;
    }
    let q_clamped = q.clamp(0.0, 1.0);
    let total = sorted_lags.len() as f64;
    let target = q_clamped * total;

    let mut counts: BTreeMap<i32, usize> = BTreeMap::new();
    for &lag in sorted_lags {
        *counts.entry(lag).or_insert(0) += 1;
    }

    let mut cum = 0.0_f64;
    for (&lag, &cnt) in &counts {
        let prev_cum = cum;
        cum += cnt as f64;
        if cum >= target && cnt > 0 {
            let frac = ((target - prev_cum) / (cnt as f64)).clamp(0.0, 1.0);
            return (lag as f64) + frac;
        }
    }
    sorted_lags.last().copied().unwrap_or(0) as f64
}

/// Egghe & Rousseau (2000) log-linear OLS exponential aging decay rate `lambda`
/// fitted over positive lag histogram bins `c(dt) ~ exp(a - lambda * dt)`.
fn fit_exponential_aging_lambda(sorted_lags: &[i32]) -> (f64, f64) {
    let mut counts: BTreeMap<i32, usize> = BTreeMap::new();
    for &lag in sorted_lags {
        if lag > 0 {
            *counts.entry(lag).or_insert(0) += 1;
        }
    }
    if counts.len() < 2 {
        return (0.0, 0.0);
    }

    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    let mut n = 0.0_f64;

    for (&lag, &cnt) in &counts {
        if cnt == 0 {
            continue;
        }
        let x = lag as f64;
        let y = (cnt as f64).ln();
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
        n += 1.0;
    }

    let denom = n * sxx - sx * sx;
    if n < 2.0 || denom.abs() < 1e-12 {
        return (0.0, 0.0);
    }
    let slope = (n * sxy - sx * sy) / denom;
    let lambda = (-slope).max(0.0);
    let exp_half_life = if lambda > 1e-6 {
        std::f64::consts::LN_2 / lambda
    } else {
        0.0
    };
    (lambda, exp_half_life)
}

pub fn compute_citation_dynamics(
    analytics: &CorpusAnalytics,
    horizon_year: i32,
    top_k: usize,
) -> CitationDynamicsReport {
    let n = analytics.papers.len();
    let cap_k = top_k.max(1);

    // Precompute normalized author surname sets for all active papers
    let author_sets: Vec<HashSet<String>> = analytics
        .papers
        .iter()
        .map(|pm| {
            extract_paper_authors(&pm.record.authors)
                .into_iter()
                .filter_map(|a| normalize_author_key(&a))
                .collect()
        })
        .collect();

    let mut all_lags: Vec<i32> = Vec::new();
    let mut same_year_edges: usize = 0;
    let mut self_citation_edges: usize = 0;
    let mut incoming_self_counts = vec![0usize; n];
    let mut disc_lags: [Vec<i32>; 6] = Default::default();
    let mut disc_edges = [0usize; 6];
    let mut disc_self_edges = [0usize; 6];

    for &(u, v) in &analytics.active_edges {
        if u >= n || v >= n {
            continue;
        }
        let citing_yr = analytics.papers[u].record.year;
        let cited_yr = analytics.papers[v].record.year;
        let d_idx = analytics.papers[u].record.disc.index();

        let is_self = !author_sets[u].is_empty()
            && !author_sets[v].is_empty()
            && author_sets[u].iter().any(|a| author_sets[v].contains(a));
        if is_self {
            self_citation_edges += 1;
            incoming_self_counts[v] += 1;
            disc_self_edges[d_idx] += 1;
        }
        disc_edges[d_idx] += 1;

        if citing_yr > 0 && cited_yr > 0 && citing_yr >= cited_yr {
            let lag = citing_yr - cited_yr;
            if lag == 0 {
                same_year_edges += 1;
            }
            all_lags.push(lag);
            disc_lags[d_idx].push(lag);
        }
    }

    all_lags.sort_unstable();
    let valid_edges = all_lags.len();
    let price_5_count = all_lags.iter().filter(|&&l| l <= 5).count();
    let price_index_5yr_pct = if valid_edges > 0 {
        100.0 * (price_5_count as f64) / (valid_edges as f64)
    } else {
        0.0
    };
    let cited_half_life_years = interpolated_lag_quantile(&all_lags, 0.50);
    let p90_citation_lag_years = interpolated_lag_quantile(&all_lags, 0.90);
    let mean_citation_lag_years = if valid_edges > 0 {
        all_lags.iter().map(|&l| l as f64).sum::<f64>() / (valid_edges as f64)
    } else {
        0.0
    };
    let immediacy_index = if n > 0 {
        (same_year_edges as f64) / (n as f64)
    } else {
        0.0
    };
    let (aging_decay_lambda, exponential_half_life_years) = fit_exponential_aging_lambda(&all_lags);
    let max_citation_lag_years = all_lags.last().copied().unwrap_or(0);

    let obsolescence = ObsolescenceSummary {
        valid_citation_edges: valid_edges,
        price_index_5yr_pct,
        cited_half_life_years,
        mean_citation_lag_years,
        p90_citation_lag_years,
        immediacy_index,
        aging_decay_lambda,
        exponential_half_life_years,
        max_citation_lag_years,
    };

    // Per-discipline obsolescence & self-citation breakdown
    let mut disciplines = Vec::new();
    for disc in Discipline::ALL {
        let idx = disc.index();
        let total_d_edges = disc_edges[idx];
        if total_d_edges == 0 && disc_lags[idx].is_empty() {
            continue;
        }
        disc_lags[idx].sort_unstable();
        let d_valid = disc_lags[idx].len();
        let d_price = if d_valid > 0 {
            100.0 * (disc_lags[idx].iter().filter(|&&l| l <= 5).count() as f64) / (d_valid as f64)
        } else {
            0.0
        };
        let d_hl = interpolated_lag_quantile(&disc_lags[idx], 0.50);
        let d_mean = if d_valid > 0 {
            disc_lags[idx].iter().map(|&l| l as f64).sum::<f64>() / (d_valid as f64)
        } else {
            0.0
        };
        let d_self_pct = if total_d_edges > 0 {
            100.0 * (disc_self_edges[idx] as f64) / (total_d_edges as f64)
        } else {
            0.0
        };
        disciplines.push(DisciplineObsolescenceEntry {
            discipline_code: disc.code().to_string(),
            discipline_name: disc.full_name().to_string(),
            valid_citation_edges: d_valid,
            price_index_5yr_pct: d_price,
            cited_half_life_years: d_hl,
            mean_citation_lag_years: d_mean,
            self_citation_rate_pct: d_self_pct,
        });
    }

    // Top self-cited papers
    let mut self_cited_rows: Vec<SelfCitationPaperEntry> = Vec::new();
    for (i, &sc_cnt) in incoming_self_counts.iter().enumerate() {
        if sc_cnt == 0 {
            continue;
        }
        let in_deg = analytics.in_adj.get(i).map(|v| v.len()).unwrap_or(0);
        let pct = if in_deg > 0 {
            100.0 * (sc_cnt as f64) / (in_deg as f64)
        } else {
            0.0
        };
        let rec = &analytics.papers[i].record;
        self_cited_rows.push(SelfCitationPaperEntry {
            rank: 0,
            paper_id: rec.id.clone(),
            short_cite: rec.short_cite(),
            title: rec.title.clone(),
            year: rec.year,
            in_degree: in_deg,
            incoming_self_citations: sc_cnt,
            self_citation_pct: pct,
        });
    }
    self_cited_rows.sort_by(|a, b| {
        b.incoming_self_citations
            .cmp(&a.incoming_self_citations)
            .then_with(|| {
                b.self_citation_pct
                    .partial_cmp(&a.self_citation_pct)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.paper_id.cmp(&b.paper_id))
    });
    let papers_with_incoming_self_cites = self_cited_rows.len();
    self_cited_rows.truncate(cap_k);
    for (idx, row) in self_cited_rows.iter_mut().enumerate() {
        row.rank = idx + 1;
    }

    let total_edges_checked = analytics.active_edges.len();
    let corpus_self_citation_rate_pct = if total_edges_checked > 0 {
        100.0 * (self_citation_edges as f64) / (total_edges_checked as f64)
    } else {
        0.0
    };

    let self_citations = SelfCitationSummary {
        total_edges_checked,
        self_citation_edges,
        corpus_self_citation_rate_pct,
        papers_with_incoming_self_cites,
        top_self_cited_papers: self_cited_rows,
    };

    // Multi-Hop Retraction Contamination Cascade (BFS along in_adj: cited -> citing)
    let mut retracted_seeds: Vec<usize> = Vec::new();
    let mut expression_of_concern_count = 0usize;
    for (i, pm) in analytics.papers.iter().enumerate() {
        let status = pm.record.retraction.status;
        if status.is_retracted_or_withdrawn() {
            retracted_seeds.push(i);
        } else if status == crate::models::RetractionStatus::ExpressionOfConcern {
            expression_of_concern_count += 1;
        }
    }

    let mut hop_dist: HashMap<usize, u8> = HashMap::new();
    let mut direct_ret_refs = vec![0usize; n];
    let mut post_ret_direct_refs = vec![0usize; n];
    let mut post_retraction_1hop_edges = 0usize;
    let mut queue: VecDeque<(usize, u8)> = VecDeque::new();

    for &seed in &retracted_seeds {
        hop_dist.insert(seed, 0);
        queue.push_back((seed, 0));
        let notice_yr = analytics.papers[seed].record.retraction.notice_year;
        if let Some(citers) = analytics.in_adj.get(seed) {
            for &citer in citers {
                if citer >= n || citer == seed {
                    continue;
                }
                if analytics.papers[citer]
                    .record
                    .retraction
                    .status
                    .is_retracted_or_withdrawn()
                {
                    continue;
                }
                direct_ret_refs[citer] += 1;
                let citing_yr = analytics.papers[citer].record.year;
                if let Some(ny) = notice_yr {
                    if citing_yr > ny {
                        post_ret_direct_refs[citer] += 1;
                        post_retraction_1hop_edges += 1;
                    }
                }
            }
        }
    }

    while let Some((curr, depth)) = queue.pop_front() {
        if depth >= 3 {
            continue;
        }
        if let Some(citers) = analytics.in_adj.get(curr) {
            for &citer in citers {
                if citer >= n {
                    continue;
                }
                if !hop_dist.contains_key(&citer) {
                    hop_dist.insert(citer, depth + 1);
                    queue.push_back((citer, depth + 1));
                }
            }
        }
    }

    let mut direct_1hop_citing_papers = 0usize;
    let mut secondary_2hop_papers = 0usize;
    let mut tertiary_3hop_papers = 0usize;
    let mut contaminated_rows: Vec<ContaminatedPaperEntry> = Vec::new();

    for (&paper_idx, &dist) in &hop_dist {
        if dist == 0 {
            continue;
        }
        match dist {
            1 => direct_1hop_citing_papers += 1,
            2 => secondary_2hop_papers += 1,
            3 => tertiary_3hop_papers += 1,
            _ => {}
        }
        let pm = &analytics.papers[paper_idx];
        let eff_cites = effective_record_citations(&pm.record, pm.in_deg);
        contaminated_rows.push(ContaminatedPaperEntry {
            rank: 0,
            paper_id: pm.record.id.clone(),
            short_cite: pm.record.short_cite(),
            title: pm.record.title.clone(),
            year: pm.record.year,
            min_hop_distance: dist,
            direct_retracted_refs: direct_ret_refs[paper_idx],
            post_retraction_direct_refs: post_ret_direct_refs[paper_idx],
            effective_citations: eff_cites,
        });
    }

    contaminated_rows.sort_by(|a, b| {
        a.min_hop_distance
            .cmp(&b.min_hop_distance)
            .then_with(|| b.post_retraction_direct_refs.cmp(&a.post_retraction_direct_refs))
            .then_with(|| b.direct_retracted_refs.cmp(&a.direct_retracted_refs))
            .then_with(|| b.effective_citations.cmp(&a.effective_citations))
            .then_with(|| a.paper_id.cmp(&b.paper_id))
    });
    contaminated_rows.truncate(cap_k);
    for (idx, row) in contaminated_rows.iter_mut().enumerate() {
        row.rank = idx + 1;
    }

    let total_contaminated_reach =
        direct_1hop_citing_papers + secondary_2hop_papers + tertiary_3hop_papers;
    let non_retracted_papers = n.saturating_sub(retracted_seeds.len());
    let contamination_rate_pct = if non_retracted_papers > 0 {
        100.0 * (total_contaminated_reach as f64) / (non_retracted_papers as f64)
    } else {
        0.0
    };

    let retraction_cascade = RetractionCascadeSummary {
        retracted_seed_count: retracted_seeds.len(),
        expression_of_concern_count,
        direct_1hop_citing_papers,
        post_retraction_1hop_edges,
        secondary_2hop_papers,
        tertiary_3hop_papers,
        total_contaminated_reach,
        contamination_rate_pct,
        top_contaminated_papers: contaminated_rows,
    };

    CitationDynamicsReport {
        schema_version: "cit-atlas-citation-dynamics/1.0".to_string(),
        horizon_year,
        total_papers: n,
        total_active_edges: analytics.active_edges.len(),
        obsolescence,
        disciplines,
        self_citations,
        retraction_cascade,
    }
}

pub fn export_citation_dynamics_json(
    report: &CitationDynamicsReport,
    path: &Path,
) -> Result<(), String> {
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| format!("Failed to serialize CitationDynamicsReport JSON: {}", e))?;
    fs::write(path, json)
        .map_err(|e| format!("Failed to write {}: {}", path.display(), e))
}

pub fn format_citation_dynamics_csv(report: &CitationDynamicsReport) -> String {
    let mut out = String::from(
        "section,rank,key,label,metric_a,metric_b,metric_c,metric_d\n",
    );
    out.push_str(&format!(
        "summary,0,corpus,{},{:.4},{:.4},{:.4},{:.4}\n",
        csv_escape(&format!(
            "PI5={:.1}% HL={:.2}y I0={:.3} Self={:.1}% Contam={}",
            report.obsolescence.price_index_5yr_pct,
            report.obsolescence.cited_half_life_years,
            report.obsolescence.immediacy_index,
            report.self_citations.corpus_self_citation_rate_pct,
            report.retraction_cascade.total_contaminated_reach
        )),
        report.obsolescence.price_index_5yr_pct,
        report.obsolescence.cited_half_life_years,
        report.self_citations.corpus_self_citation_rate_pct,
        report.retraction_cascade.contamination_rate_pct,
    ));

    for (idx, d) in report.disciplines.iter().enumerate() {
        out.push_str(&format!(
            "discipline,{},{},{},{:.4},{:.4},{:.4},{:.4}\n",
            idx + 1,
            csv_escape(&d.discipline_code),
            csv_escape(&d.discipline_name),
            d.price_index_5yr_pct,
            d.cited_half_life_years,
            d.mean_citation_lag_years,
            d.self_citation_rate_pct,
        ));
    }

    for s in &report.self_citations.top_self_cited_papers {
        out.push_str(&format!(
            "self_citation,{},{},{},{},{},{:.4},{}\n",
            s.rank,
            csv_escape(&s.paper_id),
            csv_escape(&s.short_cite),
            s.in_degree,
            s.incoming_self_citations,
            s.self_citation_pct,
            s.year,
        ));
    }

    for c in &report.retraction_cascade.top_contaminated_papers {
        out.push_str(&format!(
            "retraction_cascade,{},{},{},{},{},{},{}\n",
            c.rank,
            csv_escape(&c.paper_id),
            csv_escape(&c.short_cite),
            c.min_hop_distance,
            c.direct_retracted_refs,
            c.post_retraction_direct_refs,
            c.effective_citations,
        ));
    }

    out
}

pub fn export_citation_dynamics_csv(
    report: &CitationDynamicsReport,
    path: &Path,
) -> Result<(), String> {
    let csv = format_citation_dynamics_csv(report);
    fs::write(path, csv)
        .map_err(|e| format!("Failed to write {}: {}", path.display(), e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytics::compute_corpus_analytics;
    use crate::corpus::build_empirical_corpus;
    use crate::models::{
        AnalyticsParams, CitationEdge, OaStatus, PaperRecord, RetractionRecord, RetractionStatus,
    };

    fn make_paper(id: &str, authors: &str, year: i32, disc: Discipline) -> PaperRecord {
        PaperRecord {
            id: id.to_string(),
            title: format!("Paper {}", id),
            authors: authors.to_string(),
            year,
            venue: "Test Journal".to_string(),
            disc,
            doi: format!("10.1000/{}", id),
            arxiv_id: String::new(),
            openalex_id: String::new(),
            s2_id: String::new(),
            pmcid: String::new(),
            source_url: String::new(),
            oa_pdf_url: String::new(),
            oa_status: OaStatus::Gold,
            external_citations: Some(10),
            abstract_text: String::new(),
            terms: Vec::new(),
            concepts: Vec::new(),
            local_pdf_path: None,
            pdf_sha256: None,
            pdf_bytes: None,
            raw_references: Vec::new(),
            retraction: RetractionRecord::default(),
            datacite_links: Vec::new(),
            bio_entities: Vec::new(),
        }
    }

    #[test]
    fn price_index_and_burton_kebler_half_life_match_exact_lags() {
        let papers = vec![
            make_paper("p0", "Alice Smith", 2010, Discipline::INF),
            make_paper("p1", "Bob Jones", 2015, Discipline::INF),
            make_paper("p2", "Carol Lee", 2018, Discipline::NET),
            make_paper("p3", "David Kim", 2020, Discipline::NET),
        ];
        // Lags: p1->p0 (5y), p2->p1 (3y), p3->p0 (10y), p3->p2 (2y)
        // Sorted lags: [2, 3, 5, 10] -> 3 of 4 <= 5y => PI_5 = 75.0%
        let edges = vec![
            CitationEdge {
                source: "p1".into(),
                target: "p0".into(),
                provenance: "test".into(),
            },
            CitationEdge {
                source: "p2".into(),
                target: "p1".into(),
                provenance: "test".into(),
            },
            CitationEdge {
                source: "p3".into(),
                target: "p0".into(),
                provenance: "test".into(),
            },
            CitationEdge {
                source: "p3".into(),
                target: "p2".into(),
                provenance: "test".into(),
            },
        ];
        let analytics = compute_corpus_analytics(&papers, &edges, &AnalyticsParams::default());
        let report = compute_citation_dynamics(&analytics, 2026, 10);

        assert_eq!(report.obsolescence.valid_citation_edges, 4);
        assert!((report.obsolescence.price_index_5yr_pct - 75.0).abs() < 1e-9);
        assert!((report.obsolescence.mean_citation_lag_years - 5.0).abs() < 1e-9);
        assert!(
            report.obsolescence.cited_half_life_years >= 3.0
                && report.obsolescence.cited_half_life_years <= 5.0
        );
        assert_eq!(report.self_citations.self_citation_edges, 0);
    }

    #[test]
    fn detects_author_overlap_self_citations() {
        let papers = vec![
            make_paper("a", "Jane Doe, Alan Turing", 2018, Discipline::ML),
            make_paper("b", "Alan Turing, Ada Lovelace", 2020, Discipline::ML),
            make_paper("c", "Grace Hopper", 2021, Discipline::ML),
        ];
        // b -> a shares "Turing" (self-cite); c -> a does not
        let edges = vec![
            CitationEdge {
                source: "b".into(),
                target: "a".into(),
                provenance: "test".into(),
            },
            CitationEdge {
                source: "c".into(),
                target: "a".into(),
                provenance: "test".into(),
            },
        ];
        let analytics = compute_corpus_analytics(&papers, &edges, &AnalyticsParams::default());
        let report = compute_citation_dynamics(&analytics, 2026, 10);

        assert_eq!(report.self_citations.self_citation_edges, 1);
        assert!((report.self_citations.corpus_self_citation_rate_pct - 50.0).abs() < 1e-9);
        assert_eq!(report.self_citations.top_self_cited_papers.len(), 1);
        assert_eq!(report.self_citations.top_self_cited_papers[0].paper_id, "a");
        assert!(
            (report.self_citations.top_self_cited_papers[0].self_citation_pct - 50.0).abs() < 1e-9
        );
    }

    #[test]
    fn traces_multihop_retraction_contamination_and_post_retraction_edges() {
        let mut p0 = make_paper("ret0", "Author Zero", 2018, Discipline::EPI);
        p0.retraction = RetractionRecord {
            status: RetractionStatus::Retracted,
            source: "test".into(),
            notice_doi: "10.1000/retract0".into(),
            notice_date: "2020-05-01".into(),
            notice_year: Some(2020),
            record_id: "RW-1".into(),
            reasons: vec!["Data fabrication".into()],
        };
        let p1 = make_paper("pre_cite", "Author One", 2019, Discipline::EPI);
        let p2 = make_paper("post_cite", "Author Two", 2022, Discipline::EPI);
        let p3 = make_paper("hop2_cite", "Author Three", 2024, Discipline::EPI);
        let p4 = make_paper("clean_leaf", "Author Four", 2025, Discipline::SCI);

        let papers = vec![p0, p1, p2, p3, p4];
        let edges = vec![
            CitationEdge {
                source: "pre_cite".into(),
                target: "ret0".into(),
                provenance: "test".into(),
            },
            CitationEdge {
                source: "post_cite".into(),
                target: "ret0".into(),
                provenance: "test".into(),
            },
            CitationEdge {
                source: "hop2_cite".into(),
                target: "post_cite".into(),
                provenance: "test".into(),
            },
        ];

        let analytics = compute_corpus_analytics(&papers, &edges, &AnalyticsParams::default());
        let report = compute_citation_dynamics(&analytics, 2026, 10);
        let rc = &report.retraction_cascade;

        assert_eq!(rc.retracted_seed_count, 1);
        assert_eq!(rc.direct_1hop_citing_papers, 2);
        assert_eq!(rc.post_retraction_1hop_edges, 1);
        assert_eq!(rc.secondary_2hop_papers, 1);
        assert_eq!(rc.total_contaminated_reach, 3);
        assert!((rc.contamination_rate_pct - 75.0).abs() < 1e-9);
        assert_eq!(rc.top_contaminated_papers[0].paper_id, "post_cite");
        assert_eq!(rc.top_contaminated_papers[0].post_retraction_direct_refs, 1);
    }

    #[test]
    fn empirical_corpus_dynamics_and_exports_succeed() {
        let (papers, edges) = build_empirical_corpus();
        let analytics = compute_corpus_analytics(&papers, &edges, &AnalyticsParams::default());
        let report = compute_citation_dynamics(&analytics, 2026, 10);

        assert_eq!(report.total_papers, 47);
        assert!(report.obsolescence.valid_citation_edges > 50);
        assert!(report.obsolescence.cited_half_life_years > 0.0);
        assert!(!report.disciplines.is_empty());

        let csv = format_citation_dynamics_csv(&report);
        assert!(csv.starts_with("section,rank,key,label,metric_a,metric_b,metric_c,metric_d\n"));
        assert!(csv.contains("summary,0,corpus,"));
        assert!(csv.contains("discipline,1,"));
    }
}
