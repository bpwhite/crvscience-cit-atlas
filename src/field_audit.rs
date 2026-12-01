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

//! Field-Normalized Citation Impact (`MNCS` & `PP_top10%`, Waltman et al. 2011 / 2013),
//! Bradford's Law of Scattering (`Zones 1-3` & Multiplier `k_B`), and
//! Author Productivity Leaderboard with Discrete MLE Lotka's Law (`alpha`, `D_KS`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::analytics::{
    count_paper_authors, effective_record_citations, extract_paper_authors,
};
use crate::export::csv_escape;
use crate::models::{CorpusAnalytics, Discipline};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DisciplineFieldAudit {
    pub discipline_code: String,
    pub discipline_name: String,
    pub paper_count: usize,
    pub total_citations: u64,
    pub mean_citations: f64,
    pub mncs: f64,
    pub pp_top10_pct: f64,
    pub h_index: usize,
    pub mean_disruption_cd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VenueBradfordEntry {
    pub rank: usize,
    pub venue: String,
    pub bradford_zone: u8,
    pub paper_count: usize,
    pub cumulative_paper_share_pct: f64,
    pub total_citations: u64,
    pub mncs: f64,
    pub pp_top10_pct: f64,
    pub mean_disruption_cd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BradfordLawSummary {
    pub unique_venues: usize,
    pub zone1_venues: usize,
    pub zone2_venues: usize,
    pub zone3_venues: usize,
    pub zone1_papers: usize,
    pub zone2_papers: usize,
    pub zone3_papers: usize,
    pub bradford_multiplier_k: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthorProductivityEntry {
    pub rank: usize,
    pub author: String,
    pub paper_count: usize,
    pub fractional_papers: f64,
    pub total_citations: u64,
    pub fractional_citations: f64,
    pub h_index: usize,
    pub g_index: usize,
    pub mean_ncs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LotkaLawSummary {
    pub unique_authors: usize,
    pub single_paper_authors: usize,
    pub single_paper_share_pct: f64,
    pub max_author_papers: usize,
    pub lotka_alpha_mle: f64,
    pub ks_goodness_of_fit: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldAuditReport {
    pub schema_version: String,
    pub horizon_year: i32,
    pub total_papers: usize,
    pub total_citations: u64,
    pub corpus_mncs: f64,
    pub corpus_pp_top10_pct: f64,
    pub disciplines: Vec<DisciplineFieldAudit>,
    pub bradford_summary: BradfordLawSummary,
    pub top_venues: Vec<VenueBradfordEntry>,
    pub lotka_summary: LotkaLawSummary,
    pub top_authors: Vec<AuthorProductivityEntry>,
}

fn compute_h_and_g(cites_desc_input: &[u64]) -> (usize, usize) {
    let mut cites = cites_desc_input.to_vec();
    cites.sort_unstable_by(|a, b| b.cmp(a));
    let mut h_index = 0usize;
    for (i, &c) in cites.iter().enumerate() {
        if c >= (i + 1) as u64 {
            h_index = i + 1;
        } else {
            break;
        }
    }
    let mut g_index = 0usize;
    let mut running = 0u64;
    for (i, &c) in cites.iter().enumerate() {
        running = running.saturating_add(c);
        let g = (i + 1) as u64;
        if running >= g * g {
            g_index = i + 1;
        }
    }
    (h_index, g_index)
}

/// Computes fractional top-10% weights (`PP_top10%`, Waltman & Schreiber 2013) within a cohort slice
/// of `(paper_idx, citations)`, returning a vector aligned to `cohort` of weights in `[0.0, 1.0]`.
fn cohort_top10_fractional_flags(cohort: &[(usize, u64)]) -> Vec<f64> {
    let m = cohort.len();
    if m == 0 {
        return Vec::new();
    }
    let target_top = (m as f64) * 0.10;
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| cohort[b].1.cmp(&cohort[a].1));

    let mut flags = vec![0.0_f64; m];
    let mut allocated = 0.0_f64;
    let mut pos = 0usize;
    while pos < order.len() && allocated < target_top - 1e-12 {
        let c_val = cohort[order[pos]].1;
        let mut end = pos + 1;
        while end < order.len() && cohort[order[end]].1 == c_val {
            end += 1;
        }
        let tie_count = (end - pos) as f64;
        let remaining = (target_top - allocated).max(0.0);
        let share = (remaining / tie_count).min(1.0);
        for &idx in &order[pos..end] {
            flags[idx] = share;
        }
        allocated += tie_count * share;
        pos = end;
    }
    flags
}

fn hurwitz_zeta_trunc(alpha: f64, max_n: usize) -> f64 {
    let tail_bound = max_n.max(200);
    let mut sum = 0.0_f64;
    for k in 1..=tail_bound {
        sum += (k as f64).powf(-alpha);
    }
    // Euler-Maclaurin integral tail approximation for k > tail_bound
    let tail = (tail_bound as f64 + 0.5).powf(1.0 - alpha) / (alpha - 1.0).max(1e-6);
    (sum + tail).max(1e-12)
}

/// Estimates Lotka's discrete inverse-power exponent `alpha` (`P(x) ~ x^-alpha`) via
/// Maximum Likelihood (`L(alpha) = -alpha * sum ln(x_i) - N * ln(zeta(alpha))`)
/// and evaluates the two-sided Kolmogorov-Smirnov statistic `D_KS`.
fn fit_lotka_mle(counts: &[usize]) -> (f64, f64) {
    if counts.is_empty() {
        return (2.0, 0.0);
    }
    let n = counts.len() as f64;
    let sum_ln_x: f64 = counts.iter().map(|&c| (c.max(1) as f64).ln()).sum();
    if sum_ln_x <= 1e-12 {
        // All authors have 1 publication: steep tail at upper bound
        return (3.5, 0.0);
    }
    let max_c = counts.iter().copied().max().unwrap_or(1);

    let log_lik = |alpha: f64| -> f64 {
        -alpha * sum_ln_x - n * hurwitz_zeta_trunc(alpha, max_c.max(500)).ln()
    };

    let mut best_alpha = 2.0_f64;
    let mut best_ll = f64::NEG_INFINITY;
    for step in 0..=160 {
        let a = 1.05 + (step as f64) * 0.025;
        let ll = log_lik(a);
        if ll > best_ll {
            best_ll = ll;
            best_alpha = a;
        }
    }

    // Local golden-section refinement around best_alpha
    let mut lo = (best_alpha - 0.05).max(1.02);
    let mut hi = (best_alpha + 0.05).min(5.5);
    let phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut c_pt = hi - phi * (hi - lo);
    let mut d_pt = lo + phi * (hi - lo);
    let mut fc = log_lik(c_pt);
    let mut fd = log_lik(d_pt);
    for _ in 0..24 {
        if fc < fd {
            lo = c_pt;
            c_pt = d_pt;
            fc = fd;
            d_pt = lo + phi * (hi - lo);
            fd = log_lik(d_pt);
        } else {
            hi = d_pt;
            d_pt = c_pt;
            fd = fc;
            c_pt = hi - phi * (hi - lo);
            fc = log_lik(c_pt);
        }
    }
    let alpha_hat = 0.5 * (lo + hi);

    // Compute empirical vs theoretical CDF Kolmogorov-Smirnov distance
    let mut freq: HashMap<usize, usize> = HashMap::new();
    for &c in counts {
        *freq.entry(c.max(1)).or_insert(0) += 1;
    }
    let zeta = hurwitz_zeta_trunc(alpha_hat, max_c.max(500));
    let mut emp_cdf = 0.0_f64;
    let mut theo_cdf = 0.0_f64;
    let mut ks = 0.0_f64;
    for k in 1..=max_c {
        emp_cdf += (*freq.get(&k).unwrap_or(&0) as f64) / n;
        theo_cdf += ((k as f64).powf(-alpha_hat)) / zeta;
        ks = ks.max((emp_cdf - theo_cdf).abs());
    }

    (alpha_hat, ks)
}

/// Compute Field-Normalized Citation Impact (`MNCS`, `PP_top10%`), Bradford's Law Zones 1-3,
/// and Author Productivity with Lotka's Law MLE fit.
pub fn compute_field_audit(
    analytics: &CorpusAnalytics,
    horizon_year: i32,
    top_k: usize,
) -> FieldAuditReport {
    let n = analytics.papers.len();
    let k_limit = top_k.clamp(1, 50);

    if n == 0 {
        return FieldAuditReport {
            schema_version: "1.0".to_string(),
            horizon_year,
            total_papers: 0,
            total_citations: 0,
            corpus_mncs: 0.0,
            corpus_pp_top10_pct: 0.0,
            disciplines: Vec::new(),
            bradford_summary: BradfordLawSummary {
                unique_venues: 0,
                zone1_venues: 0,
                zone2_venues: 0,
                zone3_venues: 0,
                zone1_papers: 0,
                zone2_papers: 0,
                zone3_papers: 0,
                bradford_multiplier_k: 1.0,
            },
            top_venues: Vec::new(),
            lotka_summary: LotkaLawSummary {
                unique_authors: 0,
                single_paper_authors: 0,
                single_paper_share_pct: 0.0,
                max_author_papers: 0,
                lotka_alpha_mle: 2.0,
                ks_goodness_of_fit: 0.0,
            },
            top_authors: Vec::new(),
        };
    }

    let eff_cites: Vec<u64> = analytics
        .papers
        .iter()
        .map(|pm| effective_record_citations(&pm.record, pm.in_deg))
        .collect();
    let total_citations: u64 = eff_cites.iter().sum();

    // Group papers by (Discipline, Year) for exact field+age normalization,
    // falling back to Discipline-wide cohort if a (Discipline, Year) stratum has < 3 papers.
    let mut cell_groups: HashMap<(Discipline, i32), Vec<(usize, u64)>> = HashMap::new();
    let mut disc_groups: HashMap<Discipline, Vec<(usize, u64)>> = HashMap::new();
    for (idx, pm) in analytics.papers.iter().enumerate() {
        let c = eff_cites[idx];
        cell_groups
            .entry((pm.record.disc, pm.record.year))
            .or_default()
            .push((idx, c));
        disc_groups.entry(pm.record.disc).or_default().push((idx, c));
    }

    let corpus_mean = (total_citations as f64) / (n as f64);
    let mut paper_ncs = vec![1.0_f64; n];
    let mut paper_top10 = vec![0.0_f64; n];

    // Compute per-cohort baselines and fractional top-10% flags
    let mut handled_via_cell = vec![false; n];
    for cohort in cell_groups.values() {
        if cohort.len() >= 3 {
            let mean_c =
                (cohort.iter().map(|&(_, c)| c).sum::<u64>() as f64) / (cohort.len() as f64);
            let flags = cohort_top10_fractional_flags(cohort);
            for (&(p_idx, c), flag) in cohort.iter().zip(flags) {
                paper_ncs[p_idx] = if mean_c > 1e-12 {
                    (c as f64) / mean_c
                } else {
                    1.0
                };
                paper_top10[p_idx] = flag;
                handled_via_cell[p_idx] = true;
            }
        }
    }

    // Fallback for sparse (Discipline, Year) cells: normalize against discipline cohort
    for cohort in disc_groups.values() {
        let missing: Vec<(usize, u64)> = cohort
            .iter()
            .copied()
            .filter(|&(idx, _)| !handled_via_cell[idx])
            .collect();
        if missing.is_empty() {
            continue;
        }
        let disc_mean =
            (cohort.iter().map(|&(_, c)| c).sum::<u64>() as f64) / (cohort.len() as f64);
        let denom = if disc_mean > 1e-12 {
            disc_mean
        } else if corpus_mean > 1e-12 {
            corpus_mean
        } else {
            1.0
        };
        let disc_flags = cohort_top10_fractional_flags(cohort);
        for (&(p_idx, c), flag) in cohort.iter().zip(disc_flags) {
            if !handled_via_cell[p_idx] {
                paper_ncs[p_idx] = (c as f64) / denom;
                paper_top10[p_idx] = flag;
            }
        }
    }

    let corpus_mncs = paper_ncs.iter().sum::<f64>() / (n as f64);
    let corpus_pp_top10_pct = (paper_top10.iter().sum::<f64>() / (n as f64)) * 100.0;

    // 1. Discipline Scorecard
    let mut disciplines = Vec::new();
    for d in Discipline::ALL {
        let indices: Vec<usize> = (0..n)
            .filter(|&i| analytics.papers[i].record.disc == d)
            .collect();
        if indices.is_empty() {
            continue;
        }
        let count = indices.len();
        let cites_vec: Vec<u64> = indices.iter().map(|&i| eff_cites[i]).collect();
        let d_total: u64 = cites_vec.iter().sum();
        let (h_idx, _) = compute_h_and_g(&cites_vec);
        let d_mncs = indices.iter().map(|&i| paper_ncs[i]).sum::<f64>() / (count as f64);
        let d_top10 =
            (indices.iter().map(|&i| paper_top10[i]).sum::<f64>() / (count as f64)) * 100.0;
        let d_cd = indices
            .iter()
            .map(|&i| analytics.papers[i].disruption_cd)
            .sum::<f64>()
            / (count as f64);
        disciplines.push(DisciplineFieldAudit {
            discipline_code: d.code().to_string(),
            discipline_name: d.full_name().to_string(),
            paper_count: count,
            total_citations: d_total,
            mean_citations: (d_total as f64) / (count as f64),
            mncs: d_mncs,
            pp_top10_pct: d_top10,
            h_index: h_idx,
            mean_disruption_cd: d_cd,
        });
    }
    disciplines.sort_by(|a, b| {
        b.mncs
            .total_cmp(&a.mncs)
            .then_with(|| b.paper_count.cmp(&a.paper_count))
    });

    // 2. Bradford's Law of Scattering across Venues
    let mut venue_map: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, pm) in analytics.papers.iter().enumerate() {
        let v_name = pm.record.venue.trim();
        let key = if v_name.is_empty() {
            "Unspecified Venue".to_string()
        } else {
            v_name.to_string()
        };
        venue_map.entry(key).or_default().push(idx);
    }

    let mut venue_raw: Vec<(String, Vec<usize>, u64)> = venue_map
        .into_iter()
        .map(|(v, idxs)| {
            let c_sum: u64 = idxs.iter().map(|&i| eff_cites[i]).sum();
            (v, idxs, c_sum)
        })
        .collect();
    venue_raw.sort_by(|a, b| {
        b.1.len()
            .cmp(&a.1.len())
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let unique_venues = venue_raw.len();
    let mut cum_papers = 0usize;
    let zone1_cut = (n as f64) / 3.0;
    let zone2_cut = (2.0 * (n as f64)) / 3.0;

    let mut zone1_venues = 0usize;
    let mut zone2_venues = 0usize;
    let mut zone3_venues = 0usize;
    let mut zone1_papers = 0usize;
    let mut zone2_papers = 0usize;
    let mut zone3_papers = 0usize;

    let mut top_venues = Vec::with_capacity(venue_raw.len().min(k_limit));
    for (rank_idx, (venue, idxs, c_sum)) in venue_raw.into_iter().enumerate() {
        let prev_cum = cum_papers;
        cum_papers += idxs.len();
        let zone: u8 = if (prev_cum as f64) < zone1_cut {
            zone1_venues += 1;
            zone1_papers += idxs.len();
            1
        } else if (prev_cum as f64) < zone2_cut {
            zone2_venues += 1;
            zone2_papers += idxs.len();
            2
        } else {
            zone3_venues += 1;
            zone3_papers += idxs.len();
            3
        };
        if rank_idx < k_limit {
            let p_cnt = idxs.len() as f64;
            let v_mncs = idxs.iter().map(|&i| paper_ncs[i]).sum::<f64>() / p_cnt;
            let v_top10 = (idxs.iter().map(|&i| paper_top10[i]).sum::<f64>() / p_cnt) * 100.0;
            let v_cd = idxs
                .iter()
                .map(|&i| analytics.papers[i].disruption_cd)
                .sum::<f64>()
                / p_cnt;
            top_venues.push(VenueBradfordEntry {
                rank: rank_idx + 1,
                venue,
                bradford_zone: zone,
                paper_count: idxs.len(),
                cumulative_paper_share_pct: (cum_papers as f64 / n as f64) * 100.0,
                total_citations: c_sum,
                mncs: v_mncs,
                pp_top10_pct: v_top10,
                mean_disruption_cd: v_cd,
            });
        }
    }

    let bradford_multiplier_k = match (zone1_venues, zone2_venues, zone3_venues) {
        (z1, z2, z3) if z1 > 0 && z2 > 0 && z3 > 0 => {
            0.5 * ((z2 as f64 / z1 as f64) + (z3 as f64 / z2 as f64))
        }
        (z1, z2, _) if z1 > 0 && z2 > 0 => z2 as f64 / z1 as f64,
        _ => 1.0,
    };

    // 3. Author Productivity Leaderboard & Lotka's Law MLE
    struct AuthorAcc {
        display: String,
        cites: Vec<u64>,
        frac_papers: f64,
        frac_cites: f64,
        ncs_sum: f64,
    }
    let mut author_map: HashMap<String, AuthorAcc> = HashMap::new();
    for (idx, pm) in analytics.papers.iter().enumerate() {
        let authors = extract_paper_authors(&pm.record.authors);
        let denom = count_paper_authors(&pm.record.authors).max(authors.len()).max(1) as f64;
        let c = eff_cites[idx];
        let ncs = paper_ncs[idx];
        let mut seen_on_paper = HashMap::<String, ()>::new();
        for name in authors {
            let norm_key = name
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase();
            if norm_key.is_empty() || seen_on_paper.insert(norm_key.clone(), ()).is_some() {
                continue;
            }
            let acc = author_map.entry(norm_key).or_insert_with(|| AuthorAcc {
                display: name.clone(),
                cites: Vec::new(),
                frac_papers: 0.0,
                frac_cites: 0.0,
                ncs_sum: 0.0,
            });
            acc.cites.push(c);
            acc.frac_papers += 1.0 / denom;
            acc.frac_cites += (c as f64) / denom;
            acc.ncs_sum += ncs;
        }
    }

    let author_pub_counts: Vec<usize> = author_map.values().map(|a| a.cites.len()).collect();
    let unique_authors = author_pub_counts.len();
    let single_paper_authors = author_pub_counts.iter().filter(|&&c| c == 1).count();
    let single_paper_share_pct = if unique_authors > 0 {
        (single_paper_authors as f64 / unique_authors as f64) * 100.0
    } else {
        0.0
    };
    let max_author_papers = author_pub_counts.iter().copied().max().unwrap_or(0);
    let (lotka_alpha_mle, ks_goodness_of_fit) = fit_lotka_mle(&author_pub_counts);

    let mut author_entries: Vec<AuthorProductivityEntry> = author_map
        .into_values()
        .map(|acc| {
            let p_cnt = acc.cites.len();
            let tot_c: u64 = acc.cites.iter().sum();
            let (h_idx, g_idx) = compute_h_and_g(&acc.cites);
            AuthorProductivityEntry {
                rank: 0,
                author: acc.display,
                paper_count: p_cnt,
                fractional_papers: acc.frac_papers,
                total_citations: tot_c,
                fractional_citations: acc.frac_cites,
                h_index: h_idx,
                g_index: g_idx,
                mean_ncs: acc.ncs_sum / (p_cnt.max(1) as f64),
            }
        })
        .collect();
    author_entries.sort_by(|a, b| {
        b.h_index
            .cmp(&a.h_index)
            .then_with(|| b.fractional_citations.total_cmp(&a.fractional_citations))
            .then_with(|| b.total_citations.cmp(&a.total_citations))
            .then_with(|| a.author.cmp(&b.author))
    });
    author_entries.truncate(k_limit);
    for (i, a) in author_entries.iter_mut().enumerate() {
        a.rank = i + 1;
    }

    FieldAuditReport {
        schema_version: "1.0".to_string(),
        horizon_year,
        total_papers: n,
        total_citations,
        corpus_mncs,
        corpus_pp_top10_pct,
        disciplines,
        bradford_summary: BradfordLawSummary {
            unique_venues,
            zone1_venues,
            zone2_venues,
            zone3_venues,
            zone1_papers,
            zone2_papers,
            zone3_papers,
            bradford_multiplier_k,
        },
        top_venues,
        lotka_summary: LotkaLawSummary {
            unique_authors,
            single_paper_authors,
            single_paper_share_pct,
            max_author_papers,
            lotka_alpha_mle,
            ks_goodness_of_fit,
        },
        top_authors: author_entries,
    }
}

pub fn format_field_audit_csv(report: &FieldAuditReport) -> String {
    let mut lines = Vec::new();
    lines.push("section,rank,key,label_or_zone,papers_or_count,metric_a,metric_b,metric_c,metric_d".to_string());

    lines.push(format!(
        "summary,1,corpus_overview,horizon_{},{},{},{:.4},{:.2},{:.4}",
        report.horizon_year,
        report.total_papers,
        report.total_citations,
        report.corpus_mncs,
        report.corpus_pp_top10_pct,
        report.lotka_summary.lotka_alpha_mle
    ));
    lines.push(format!(
        "summary,2,bradford_lotka,zones_{}/{}/{},{},{:.4},{:.2},{:.4},{:.4}",
        report.bradford_summary.zone1_venues,
        report.bradford_summary.zone2_venues,
        report.bradford_summary.zone3_venues,
        report.lotka_summary.unique_authors,
        report.bradford_summary.bradford_multiplier_k,
        report.lotka_summary.single_paper_share_pct,
        report.lotka_summary.lotka_alpha_mle,
        report.lotka_summary.ks_goodness_of_fit
    ));

    for (i, d) in report.disciplines.iter().enumerate() {
        lines.push(format!(
            "discipline,{},{},{},{},{},{:.4},{:.2},{:.4}",
            i + 1,
            csv_escape(&d.discipline_code),
            csv_escape(&d.discipline_name),
            d.paper_count,
            d.total_citations,
            d.mncs,
            d.pp_top10_pct,
            d.mean_disruption_cd
        ));
    }

    for v in &report.top_venues {
        lines.push(format!(
            "bradford_venue,{},{},Zone_{},{},{},{:.4},{:.2},{:.2}",
            v.rank,
            csv_escape(&v.venue),
            v.bradford_zone,
            v.paper_count,
            v.total_citations,
            v.mncs,
            v.pp_top10_pct,
            v.cumulative_paper_share_pct
        ));
    }

    for a in &report.top_authors {
        lines.push(format!(
            "author,{},{},h{}_g{},{},{},{:.2},{:.2},{:.4}",
            a.rank,
            csv_escape(&a.author),
            a.h_index,
            a.g_index,
            a.paper_count,
            a.total_citations,
            a.fractional_citations,
            a.fractional_papers,
            a.mean_ncs
        ));
    }

    lines.join("\n")
}

pub fn export_field_audit_json(report: &FieldAuditReport, path: &Path) -> Result<(), String> {
    let body = serde_json::to_string_pretty(report)
        .map_err(|e| format!("Failed serializing field audit JSON: {}", e))?;
    fs::write(path, body).map_err(|e| format!("Failed writing field audit JSON {:?}: {}", path, e))
}

pub fn export_field_audit_csv(report: &FieldAuditReport, path: &Path) -> Result<(), String> {
    let body = format_field_audit_csv(report);
    fs::write(path, body).map_err(|e| format!("Failed writing field audit CSV {:?}: {}", path, e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytics::compute_corpus_analytics;
    use crate::corpus::build_empirical_corpus;
    use crate::models::{AnalyticsParams, CitationEdge, OaStatus, PaperRecord};

    fn mk_rec(id: &str, authors: &str, year: i32, venue: &str, disc: Discipline, cites: u64) -> PaperRecord {
        PaperRecord {
            id: id.to_string(),
            title: id.to_string(),
            authors: authors.to_string(),
            year,
            venue: venue.to_string(),
            disc,
            doi: String::new(),
            arxiv_id: String::new(),
            openalex_id: String::new(),
            s2_id: String::new(),
            pmcid: String::new(),
            source_url: String::new(),
            oa_pdf_url: String::new(),
            oa_status: OaStatus::Gold,
            external_citations: Some(cites),
            abstract_text: String::new(),
            terms: Vec::new(),
            concepts: Vec::new(),
            local_pdf_path: None,
            pdf_sha256: None,
            pdf_bytes: None,
            raw_references: Vec::new(),
            retraction: Default::default(),
            datacite_links: Vec::new(),
            bio_entities: Vec::new(),
        }
    }

    #[test]
    fn mncs_cohort_expectation_equals_unity_and_pp_top10_is_exact() {
        // 10 papers in same (INF, 2020) cohort: expected MNCS == 1.0, PP_top10% == 10.0%
        let mut papers = Vec::new();
        for i in 0..10 {
            papers.push(mk_rec(
                &format!("p{i}"),
                &format!("Author {i}"),
                2020,
                if i < 5 { "Core Journal A" } else if i < 8 { "Mid Journal B" } else { "Tail Journal C" },
                Discipline::INF,
                (i as u64 + 1) * 10,
            ));
        }
        let analytics = compute_corpus_analytics(&papers, &[], &AnalyticsParams::default());
        let report = compute_field_audit(&analytics, 2026, 15);

        assert_eq!(report.total_papers, 10);
        assert!((report.corpus_mncs - 1.0).abs() < 1e-9);
        assert!((report.corpus_pp_top10_pct - 10.0).abs() < 1e-9);
        assert_eq!(report.disciplines.len(), 1);
        assert!((report.disciplines[0].mncs - 1.0).abs() < 1e-9);
        assert_eq!(report.bradford_summary.unique_venues, 3);
        assert_eq!(report.top_venues[0].venue, "Core Journal A");
        assert_eq!(report.top_venues[0].bradford_zone, 1);
    }

    #[test]
    fn lotka_mle_and_bradford_zones_work_on_empirical_corpus() {
        let (papers, edges) = build_empirical_corpus();
        let analytics = compute_corpus_analytics(&papers, &edges, &AnalyticsParams::default());
        let report = compute_field_audit(&analytics, 2026, 20);

        assert_eq!(report.total_papers, papers.len());
        assert!(report.disciplines.len() >= 4);
        assert!(report.corpus_mncs > 0.5 && report.corpus_mncs < 2.0);
        assert!(report.lotka_summary.unique_authors >= 40);
        assert!(report.lotka_summary.lotka_alpha_mle >= 1.05 && report.lotka_summary.lotka_alpha_mle <= 5.5);
        assert!(report.lotka_summary.ks_goodness_of_fit >= 0.0 && report.lotka_summary.ks_goodness_of_fit <= 1.0);
        assert!(report.bradford_summary.zone1_venues >= 1);
        assert!(!report.top_authors.is_empty());

        let csv_txt = format_field_audit_csv(&report);
        assert!(csv_txt.contains("section,rank,key,label_or_zone"));
        assert!(csv_txt.contains("discipline,"));
        assert!(csv_txt.contains("bradford_venue,"));
        assert!(csv_txt.contains("author,"));
    }

    #[test]
    fn author_fractionalization_handles_last_comma_first_without_splitting_surnames() {
        let papers = vec![
            mk_rec("p1", "Shannon, Claude E.", 1948, "BSTJ", Discipline::INF, 100),
            mk_rec("p2", "Shannon, Claude E.; Weaver, Warren", 1949, "UI Press", Discipline::INF, 80),
        ];
        let edges = vec![CitationEdge {
            source: "p2".to_string(),
            target: "p1".to_string(),
            provenance: "test".to_string(),
        }];
        let analytics = compute_corpus_analytics(&papers, &edges, &AnalyticsParams::default());
        let report = compute_field_audit(&analytics, 2026, 10);

        assert_eq!(report.lotka_summary.unique_authors, 2);
        let shannon = report
            .top_authors
            .iter()
            .find(|a| a.author.contains("Shannon"))
            .unwrap();
        assert_eq!(shannon.paper_count, 2);
        assert!((shannon.fractional_papers - 1.5).abs() < 1e-9);
        assert!((shannon.fractional_citations - 140.0).abs() < 1e-9);
        assert_eq!(shannon.h_index, 2);
    }
}
