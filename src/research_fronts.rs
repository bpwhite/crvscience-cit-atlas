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

//! Citation Concentration Inequality, Exact Batagelj-Zaversnik k-Core Decomposition &
//! Temporal Research-Front Burst Audit:
//! - Computes exact citation Gini coefficient, Top-1%/Top-10% shares, Palma ratio, zero-cited
//!   fraction, and Clauset-Shalizi-Newman (2009) power-law tail exponent (alpha, x_min, KS D).
//! - Runs O(V + E) Batagelj-Zaversnik undirected k-core peeling to quantify core-periphery
//!   stratification (k_max, core vs. periphery citation & disruption contrast).
//! - Scores Louvain communities via signed Binomial log-likelihood ratio (LLR) recent-window
//!   burst detection and velocity ratio to classify Emerging Fronts, Hot Topics, and Mature Cores.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::export::csv_escape;
use crate::models::CorpusAnalytics;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CitationInequalityMetrics {
    pub papers_evaluated: usize,
    pub total_citations: usize,
    pub mean_citations: f64,
    pub zero_cited_count: usize,
    pub zero_cited_pct: f64,
    pub gini_coefficient: f64,
    pub top_1_pct_share_pct: f64,
    pub top_10_pct_share_pct: f64,
    pub bottom_40_pct_share_pct: f64,
    pub palma_ratio: Option<f64>,
    pub csn_xmin: Option<usize>,
    pub csn_alpha: Option<f64>,
    pub csn_ks_distance: Option<f64>,
    pub csn_tail_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KCoreShellSummary {
    pub k_shell: usize,
    pub paper_count: usize,
    pub share_pct: f64,
    pub mean_citations: f64,
    pub mean_disruption_cd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResearchFrontEntry {
    pub rank: usize,
    pub community_id: usize,
    pub dominant_discipline: String,
    pub paper_count: usize,
    pub recent_paper_count: usize,
    pub recent_share_pct: f64,
    pub mean_pub_year: f64,
    pub mean_citations: f64,
    pub mean_v_exp: f64,
    pub velocity_ratio: f64,
    pub signed_burst_llr: f64,
    pub mean_disruption_cd: f64,
    pub mean_k_core: f64,
    pub lifecycle_regime: String,
    pub exemplar_cite: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorePaperAuditEntry {
    pub rank: usize,
    pub paper_id: String,
    pub short_cite: String,
    pub year: i32,
    pub discipline: String,
    pub community_id: usize,
    pub k_core: usize,
    pub citations: usize,
    pub v_exp: f64,
    pub beauty_b: f64,
    pub disruption_cd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResearchFrontsAuditReport {
    pub schema: String,
    pub horizon_year: i32,
    pub recent_window_years: i32,
    pub papers_evaluated: usize,
    pub inequality: CitationInequalityMetrics,
    pub max_k_core: usize,
    pub max_core_paper_count: usize,
    pub max_core_share_pct: f64,
    pub core_mean_citations: f64,
    pub periphery_mean_citations: f64,
    pub emerging_front_count: usize,
    pub k_core_shells: Vec<KCoreShellSummary>,
    pub research_fronts: Vec<ResearchFrontEntry>,
    pub top_core_papers: Vec<CorePaperAuditEntry>,
}

/// Exact O(V + E) Batagelj-Zaversnik (2003) undirected k-core decomposition.
pub fn compute_k_core_numbers(undir_adj: &[Vec<usize>]) -> Vec<usize> {
    let n = undir_adj.len();
    if n == 0 {
        return Vec::new();
    }

    // Deduplicate undirected neighbors (excluding self-loops)
    let mut adj: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut deg: Vec<usize> = vec![0; n];
    let mut max_deg = 0usize;
    for (u, nbrs) in undir_adj.iter().enumerate() {
        let mut seen = HashSet::with_capacity(nbrs.len());
        let mut clean = Vec::with_capacity(nbrs.len());
        for &v in nbrs {
            if v < n && v != u && seen.insert(v) {
                clean.push(v);
            }
        }
        deg[u] = clean.len();
        if deg[u] > max_deg {
            max_deg = deg[u];
        }
        adj.push(clean);
    }

    let mut bin = vec![0usize; max_deg + 1];
    for &d in &deg {
        bin[d] += 1;
    }
    let mut start = 0usize;
    for b in &mut bin {
        let num = *b;
        *b = start;
        start += num;
    }

    let mut pos = vec![0usize; n];
    let mut vert = vec![0usize; n];
    for v in 0..n {
        let d = deg[v];
        pos[v] = bin[d];
        vert[pos[v]] = v;
        bin[d] += 1;
    }
    for d in (1..=max_deg).rev() {
        bin[d] = bin[d - 1];
    }
    bin[0] = 0;

    for i in 0..n {
        let v = vert[i];
        let dv = deg[v];
        for &u in &adj[v] {
            if deg[u] > dv {
                let du = deg[u];
                let pu = pos[u];
                let pw = bin[du];
                let w = vert[pw];
                if u != w {
                    pos[u] = pw;
                    vert[pu] = w;
                    pos[w] = pu;
                    vert[pw] = u;
                }
                bin[du] += 1;
                deg[u] -= 1;
            }
        }
    }

    deg
}

/// Computes citation concentration inequality metrics and Clauset-Shalizi-Newman (2009)
/// discrete power-law tail fit `(x_min, alpha, KS D)`.
pub fn compute_citation_inequality(citations: &[usize]) -> CitationInequalityMetrics {
    let n = citations.len();
    if n == 0 {
        return CitationInequalityMetrics {
            papers_evaluated: 0,
            total_citations: 0,
            mean_citations: 0.0,
            zero_cited_count: 0,
            zero_cited_pct: 0.0,
            gini_coefficient: 0.0,
            top_1_pct_share_pct: 0.0,
            top_10_pct_share_pct: 0.0,
            bottom_40_pct_share_pct: 0.0,
            palma_ratio: None,
            csn_xmin: None,
            csn_alpha: None,
            csn_ks_distance: None,
            csn_tail_count: 0,
        };
    }

    let mut sorted = citations.to_vec();
    sorted.sort_unstable();
    let total_citations: usize = sorted.iter().sum();
    let nf = n as f64;
    let total_f = total_citations as f64;
    let mean_citations = total_f / nf;
    let zero_cited_count = sorted.iter().filter(|&&c| c == 0).count();
    let zero_cited_pct = 100.0 * (zero_cited_count as f64) / nf;

    let gini_coefficient = if total_citations > 0 && n > 1 {
        let mut weighted = 0.0_f64;
        for (idx, &c) in sorted.iter().enumerate() {
            let rank = (idx + 1) as f64;
            weighted += (2.0 * rank - nf - 1.0) * (c as f64);
        }
        (weighted / (nf * total_f)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let top_1_k = ((nf * 0.01).ceil() as usize).clamp(1, n);
    let top_10_k = ((nf * 0.10).ceil() as usize).clamp(1, n);
    let bot_40_k = ((nf * 0.40).floor() as usize).clamp(1, n);

    let top_1_sum: usize = sorted[n - top_1_k..].iter().sum();
    let top_10_sum: usize = sorted[n - top_10_k..].iter().sum();
    let bot_40_sum: usize = sorted[..bot_40_k].iter().sum();

    let top_1_pct_share_pct = if total_citations > 0 {
        100.0 * (top_1_sum as f64) / total_f
    } else {
        0.0
    };
    let top_10_pct_share_pct = if total_citations > 0 {
        100.0 * (top_10_sum as f64) / total_f
    } else {
        0.0
    };
    let bottom_40_pct_share_pct = if total_citations > 0 {
        100.0 * (bot_40_sum as f64) / total_f
    } else {
        0.0
    };
    let palma_ratio = if bot_40_sum > 0 {
        Some((top_10_sum as f64) / (bot_40_sum as f64))
    } else {
        None
    };

    // Clauset-Shalizi-Newman (2009) discrete power-law tail MLE across candidate x_min >= 1
    let mut candidate_xmins: Vec<usize> = sorted.iter().copied().filter(|&c| c >= 1).collect();
    candidate_xmins.dedup();
    let mut best_fit: Option<(usize, f64, f64, usize)> = None;

    for xmin in candidate_xmins {
        let tail: Vec<usize> = sorted.iter().copied().filter(|&c| c >= xmin).collect();
        let m = tail.len();
        if m < 5 {
            continue;
        }
        let denom: f64 = tail
            .iter()
            .map(|&c| ((c as f64) / ((xmin as f64) - 0.5)).ln())
            .sum();
        if denom <= 1e-12 || !denom.is_finite() {
            continue;
        }
        let alpha = 1.0 + (m as f64) / denom;
        if !alpha.is_finite() || alpha <= 1.05 {
            continue;
        }
        // Approximate KS distance between empirical tail CDF and continuous-corrected power-law CDF
        let mut max_ks = 0.0_f64;
        for (idx, &c) in tail.iter().enumerate() {
            let emp_cdf = ((idx + 1) as f64) / (m as f64);
            let model_cdf = 1.0 - (((c as f64) + 0.5) / ((xmin as f64) - 0.5)).powf(1.0 - alpha);
            let d = (emp_cdf - model_cdf.clamp(0.0, 1.0)).abs();
            if d > max_ks {
                max_ks = d;
            }
        }
        let replace = match best_fit {
            None => true,
            Some((_, _, best_ks, _)) => max_ks < best_ks,
        };
        if replace {
            best_fit = Some((xmin, alpha, max_ks, m));
        }
    }

    let (csn_xmin, csn_alpha, csn_ks_distance, csn_tail_count) = match best_fit {
        Some((xm, a, ks, cnt)) => (Some(xm), Some(a), Some(ks), cnt),
        None => (None, None, None, 0),
    };

    CitationInequalityMetrics {
        papers_evaluated: n,
        total_citations,
        mean_citations,
        zero_cited_count,
        zero_cited_pct,
        gini_coefficient,
        top_1_pct_share_pct,
        top_10_pct_share_pct,
        bottom_40_pct_share_pct,
        palma_ratio,
        csn_xmin,
        csn_alpha,
        csn_ks_distance,
        csn_tail_count,
    }
}

/// Signed Binomial log-likelihood ratio burst score comparing a community's recent-window share
/// `k / n` against the corpus baseline rate `p0`. Positive when `k/n > p0`, negative otherwise.
fn signed_binomial_burst_llr(k: usize, n: usize, p0: f64) -> f64 {
    if n == 0 || !p0.is_finite() || p0 <= 1e-9 || p0 >= 1.0 - 1e-9 {
        return 0.0;
    }
    let kf = k as f64;
    let nf = n as f64;
    let p_hat = (kf / nf).clamp(1e-9, 1.0 - 1e-9);
    let term1 = if k > 0 { kf * (p_hat / p0).ln() } else { 0.0 };
    let term2 = if k < n {
        (nf - kf) * ((1.0 - p_hat) / (1.0 - p0)).ln()
    } else {
        0.0
    };
    let g2 = (2.0 * (term1 + term2)).max(0.0);
    if (kf / nf) >= p0 {
        g2
    } else {
        -g2
    }
}

/// Computes Citation Concentration Inequality, exact k-Core Decomposition, and
/// Temporal Research-Front Burst Detection over `analytics`.
pub fn compute_research_fronts_audit(
    analytics: &CorpusAnalytics,
    horizon_year: i32,
    recent_window_years: i32,
    top_k: usize,
) -> ResearchFrontsAuditReport {
    let n = analytics.papers.len();
    let recent_span = recent_window_years.clamp(1, 20);
    let recent_cutoff = horizon_year - recent_span + 1;

    let citations: Vec<usize> = analytics.papers.iter().map(|p| p.in_deg).collect();
    let inequality = compute_citation_inequality(&citations);
    let k_cores = compute_k_core_numbers(&analytics.undir_adj);
    let max_k_core = k_cores.iter().copied().max().unwrap_or(0);

    // k-Core shell summaries
    let mut shell_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (idx, &k) in k_cores.iter().enumerate() {
        shell_groups.entry(k).or_default().push(idx);
    }
    let k_core_shells: Vec<KCoreShellSummary> = shell_groups
        .iter()
        .map(|(&k_shell, idxs)| {
            let cnt = idxs.len();
            let mean_c = idxs
                .iter()
                .map(|&i| analytics.papers[i].in_deg as f64)
                .sum::<f64>()
                / (cnt.max(1) as f64);
            let mean_cd = idxs
                .iter()
                .map(|&i| analytics.papers[i].disruption_cd)
                .sum::<f64>()
                / (cnt.max(1) as f64);
            KCoreShellSummary {
                k_shell,
                paper_count: cnt,
                share_pct: if n > 0 {
                    100.0 * (cnt as f64) / (n as f64)
                } else {
                    0.0
                },
                mean_citations: mean_c,
                mean_disruption_cd: mean_cd,
            }
        })
        .collect();

    let mut core_cites_sum = 0.0_f64;
    let mut core_count = 0usize;
    let mut periph_cites_sum = 0.0_f64;
    let mut periph_count = 0usize;
    for (i, &k) in k_cores.iter().enumerate() {
        let c = analytics.papers[i].in_deg as f64;
        if k == max_k_core {
            core_cites_sum += c;
            core_count += 1;
        } else {
            periph_cites_sum += c;
            periph_count += 1;
        }
    }
    let core_mean_citations = if core_count > 0 {
        core_cites_sum / (core_count as f64)
    } else {
        0.0
    };
    let periphery_mean_citations = if periph_count > 0 {
        periph_cites_sum / (periph_count as f64)
    } else {
        0.0
    };
    let max_core_share_pct = if n > 0 {
        100.0 * (core_count as f64) / (n as f64)
    } else {
        0.0
    };

    // Corpus-wide recent share & mean velocity baseline for community burst comparison
    let corpus_recent_count = analytics
        .papers
        .iter()
        .filter(|p| p.record.year >= recent_cutoff)
        .count();
    let corpus_recent_rate = if n > 0 {
        (corpus_recent_count as f64) / (n as f64)
    } else {
        0.0
    };
    let corpus_mean_v_exp = if n > 0 {
        analytics.papers.iter().map(|p| p.v_exp).sum::<f64>() / (n as f64)
    } else {
        0.0
    };

    // Group papers by Louvain community for research-front burst scoring
    let mut comm_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, p) in analytics.papers.iter().enumerate() {
        comm_groups.entry(p.louvain_comm).or_default().push(i);
    }

    let mut research_fronts: Vec<ResearchFrontEntry> = Vec::with_capacity(comm_groups.len());
    for (comm_id, idxs) in comm_groups {
        let cnt = idxs.len();
        if cnt == 0 {
            continue;
        }
        let recent_cnt = idxs
            .iter()
            .filter(|&&i| analytics.papers[i].record.year >= recent_cutoff)
            .count();
        let recent_share_pct = 100.0 * (recent_cnt as f64) / (cnt as f64);
        let mean_year = idxs
            .iter()
            .map(|&i| analytics.papers[i].record.year as f64)
            .sum::<f64>()
            / (cnt as f64);
        let mean_cites = idxs
            .iter()
            .map(|&i| analytics.papers[i].in_deg as f64)
            .sum::<f64>()
            / (cnt as f64);
        let mean_v = idxs
            .iter()
            .map(|&i| analytics.papers[i].v_exp)
            .sum::<f64>()
            / (cnt as f64);
        let velocity_ratio = if corpus_mean_v_exp > 1e-12 {
            mean_v / corpus_mean_v_exp
        } else {
            1.0
        };
        let signed_burst_llr = signed_binomial_burst_llr(recent_cnt, cnt, corpus_recent_rate);
        let mean_cd = idxs
            .iter()
            .map(|&i| analytics.papers[i].disruption_cd)
            .sum::<f64>()
            / (cnt as f64);
        let mean_k = idxs
            .iter()
            .map(|&i| k_cores.get(i).copied().unwrap_or(0) as f64)
            .sum::<f64>()
            / (cnt as f64);

        let mut disc_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        for &i in &idxs {
            *disc_counts
                .entry(analytics.papers[i].record.disc.code())
                .or_insert(0) += 1;
        }
        let dominant_discipline = disc_counts
            .into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(a.0)))
            .map(|(code, _)| code.to_string())
            .unwrap_or_else(|| "INF".to_string());

        let exemplar_cite = idxs
            .iter()
            .max_by(|&&a, &&b| {
                let pa = &analytics.papers[a];
                let pb = &analytics.papers[b];
                pa.v_exp
                    .total_cmp(&pb.v_exp)
                    .then_with(|| pa.in_deg.cmp(&pb.in_deg))
            })
            .map(|&i| analytics.papers[i].record.short_cite())
            .unwrap_or_default();

        let lifecycle_regime = if signed_burst_llr >= 1.5 && recent_share_pct >= 25.0 {
            "Emerging Front"
        } else if velocity_ratio >= 1.15 || signed_burst_llr > 0.25 {
            "Accelerating Hot Topic"
        } else if mean_k >= (max_k_core as f64 * 0.65).max(1.0) {
            "Mature Core"
        } else {
            "Legacy / Consolidating"
        };

        research_fronts.push(ResearchFrontEntry {
            rank: 0,
            community_id: comm_id,
            dominant_discipline,
            paper_count: cnt,
            recent_paper_count: recent_cnt,
            recent_share_pct,
            mean_pub_year: mean_year,
            mean_citations: mean_cites,
            mean_v_exp: mean_v,
            velocity_ratio,
            signed_burst_llr,
            mean_disruption_cd: mean_cd,
            mean_k_core: mean_k,
            lifecycle_regime: lifecycle_regime.to_string(),
            exemplar_cite,
        });
    }

    research_fronts.sort_by(|a, b| {
        b.signed_burst_llr
            .total_cmp(&a.signed_burst_llr)
            .then_with(|| b.velocity_ratio.total_cmp(&a.velocity_ratio))
            .then_with(|| b.paper_count.cmp(&a.paper_count))
            .then_with(|| a.community_id.cmp(&b.community_id))
    });
    for (idx, rf) in research_fronts.iter_mut().enumerate() {
        rf.rank = idx + 1;
    }

    let emerging_front_count = research_fronts
        .iter()
        .filter(|rf| {
            rf.lifecycle_regime == "Emerging Front"
                || rf.lifecycle_regime == "Accelerating Hot Topic"
        })
        .count();

    let mut top_core_papers: Vec<CorePaperAuditEntry> = analytics
        .papers
        .iter()
        .enumerate()
        .map(|(i, p)| CorePaperAuditEntry {
            rank: 0,
            paper_id: p.record.id.clone(),
            short_cite: p.record.short_cite(),
            year: p.record.year,
            discipline: p.record.disc.code().to_string(),
            community_id: p.louvain_comm,
            k_core: k_cores.get(i).copied().unwrap_or(0),
            citations: p.in_deg,
            v_exp: p.v_exp,
            beauty_b: p.beauty_b,
            disruption_cd: p.disruption_cd,
        })
        .collect();
    top_core_papers.sort_by(|a, b| {
        b.k_core
            .cmp(&a.k_core)
            .then_with(|| b.citations.cmp(&a.citations))
            .then_with(|| b.v_exp.total_cmp(&a.v_exp))
            .then_with(|| a.paper_id.cmp(&b.paper_id))
    });
    top_core_papers.truncate(top_k.max(1));
    for (idx, p) in top_core_papers.iter_mut().enumerate() {
        p.rank = idx + 1;
    }

    ResearchFrontsAuditReport {
        schema: "cit_atlas_research_fronts_audit_v1".to_string(),
        horizon_year,
        recent_window_years: recent_span,
        papers_evaluated: n,
        inequality,
        max_k_core,
        max_core_paper_count: core_count,
        max_core_share_pct,
        core_mean_citations,
        periphery_mean_citations,
        emerging_front_count,
        k_core_shells,
        research_fronts,
        top_core_papers,
    }
}

pub fn export_research_fronts_json(
    report: &ResearchFrontsAuditReport,
    path: &Path,
) -> Result<(), String> {
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| format!("Failed to serialize research fronts JSON: {e}"))?;
    fs::write(path, json).map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

pub fn export_research_fronts_csv(
    report: &ResearchFrontsAuditReport,
    path: &Path,
) -> Result<(), String> {
    let mut out = String::from(
        "record_type,rank,id_or_community,label,discipline,papers_or_kcore,recent_share_or_cites,burst_llr_or_vexp,velocity_or_beauty,disruption_cd,regime_or_exemplar\n",
    );
    for rf in &report.research_fronts {
        out.push_str(&format!(
            "RESEARCH_FRONT,{},C{},{},{},{},{:.2},{:.4},{:.4},{:.4},{}\n",
            rf.rank,
            rf.community_id,
            csv_escape(&rf.exemplar_cite),
            rf.dominant_discipline,
            rf.paper_count,
            rf.recent_share_pct,
            rf.signed_burst_llr,
            rf.velocity_ratio,
            rf.mean_disruption_cd,
            csv_escape(&rf.lifecycle_regime),
        ));
    }
    for sh in &report.k_core_shells {
        out.push_str(&format!(
            "KCORE_SHELL,0,k{},k-core shell {},ALL,{},{:.2},{:.4},0.0000,{:.4},share={:.1}%\n",
            sh.k_shell,
            sh.k_shell,
            sh.paper_count,
            sh.mean_citations,
            sh.share_pct,
            sh.mean_disruption_cd,
            sh.share_pct,
        ));
    }
    for p in &report.top_core_papers {
        out.push_str(&format!(
            "CORE_PAPER,{},{},{},{},{},{},{:.4},{:.4},{:.4},C{} ({})\n",
            p.rank,
            csv_escape(&p.paper_id),
            csv_escape(&p.short_cite),
            p.discipline,
            p.k_core,
            p.citations,
            p.v_exp,
            p.beauty_b,
            p.disruption_cd,
            p.community_id,
            p.year,
        ));
    }
    fs::write(path, out).map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytics::compute_corpus_analytics;
    use crate::corpus::build_empirical_corpus;
    use crate::models::AnalyticsParams;

    #[test]
    fn k_core_decomposition_separates_clique_core_from_pendant_periphery() {
        // Nodes 0..4 form a K4 clique (k-core = 3); nodes 4 and 5 are pendants attached to 0 (k-core = 1)
        let adj = vec![
            vec![1, 2, 3, 4, 5],
            vec![0, 2, 3],
            vec![0, 1, 3],
            vec![0, 1, 2],
            vec![0],
            vec![0],
        ];
        let cores = compute_k_core_numbers(&adj);
        assert_eq!(cores, vec![3, 3, 3, 3, 1, 1]);
    }

    #[test]
    fn citation_inequality_computes_exact_gini_palma_and_csn_tail() {
        // Perfectly equal citations -> Gini = 0.0
        let eq = compute_citation_inequality(&[10, 10, 10, 10, 10]);
        assert!(eq.gini_coefficient.abs() < 1e-12);
        assert_eq!(eq.zero_cited_count, 0);

        // Highly skewed distribution -> high Gini, valid CSN alpha > 1
        let skewed = [0, 0, 0, 1, 1, 2, 2, 3, 5, 8, 15, 40, 120];
        let sk = compute_citation_inequality(&skewed);
        assert!(sk.gini_coefficient > 0.65 && sk.gini_coefficient < 1.0);
        assert_eq!(sk.zero_cited_count, 3);
        assert!(sk.top_10_pct_share_pct > 50.0);
        assert!(sk.csn_alpha.is_some_and(|a| a > 1.0 && a < 6.0));
        assert!(sk.csn_ks_distance.is_some_and(|d| d >= 0.0 && d <= 1.0));
    }

    #[test]
    fn empirical_corpus_research_fronts_audit_and_exports_succeed() {
        let (papers, edges) = build_empirical_corpus();
        let params = AnalyticsParams::default();
        let analytics = compute_corpus_analytics(&papers, &edges, &params);
        let report = compute_research_fronts_audit(&analytics, params.horizon_year, 6, 10);

        assert_eq!(report.papers_evaluated, analytics.papers.len());
        assert!(report.max_k_core >= 2);
        assert!(!report.k_core_shells.is_empty());
        assert!(!report.research_fronts.is_empty());
        assert!(!report.top_core_papers.is_empty());
        assert!(report.inequality.gini_coefficient > 0.2);

        let tmp_json = std::env::temp_dir().join("cit_atlas_rf_test.json");
        let tmp_csv = std::env::temp_dir().join("cit_atlas_rf_test.csv");
        export_research_fronts_json(&report, &tmp_json).expect("write RF json");
        export_research_fronts_csv(&report, &tmp_csv).expect("write RF csv");
        let json_txt = fs::read_to_string(&tmp_json).expect("read RF json");
        let csv_txt = fs::read_to_string(&tmp_csv).expect("read RF csv");
        assert!(json_txt.contains("\"cit_atlas_research_fronts_audit_v1\""));
        assert!(csv_txt.contains("RESEARCH_FRONT,"));
        assert!(csv_txt.contains("KCORE_SHELL,"));
        assert!(csv_txt.contains("CORE_PAPER,"));
        let _ = fs::remove_file(&tmp_json);
        let _ = fs::remove_file(&tmp_csv);
    }
}
