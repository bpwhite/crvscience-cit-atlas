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

//! Interdisciplinarity (Rao-Stirling Diversity) & Gould-Fernandez 5-Role Structural Brokerage Audit:
//! - Stirling (2007) / Porter & Rafols (2009) Rao-Stirling Diversity Index:
//!   Delta = sum_{i != j} d_{ij} p_i p_j, with cosine disparity d_{ij} = 1 - cos(c_i, c_j)
//!   over the inter-community citation profile matrix, decomposed into Variety (V),
//!   normalized Shannon Balance (E), and mean Disparity (D).
//! - Gould & Fernandez (1989) 5-role directed structural brokerage census on open directed
//!   2-paths (u -> b -> w where u != w and (u, w) not in E):
//!   Coordinator, Itinerant Broker, Gatekeeper, Representative, and Liaison.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::export::csv_escape;
use crate::models::CorpusAnalytics;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BrokerageRoleCounts {
    /// g_u == g_b == g_w (internal mediation within a single community)
    pub coordinator: usize,
    /// g_u == g_w != g_b (external consultant bridging two members of another community)
    pub itinerant_broker: usize,
    /// g_u != g_b == g_w (absorbs external citations into own community)
    pub gatekeeper: usize,
    /// g_u == g_b != g_w (exports own community's ideas to an external community)
    pub representative: usize,
    /// g_u, g_b, g_w all distinct (pure cross-boundary mediator across three communities)
    pub liaison: usize,
}

impl BrokerageRoleCounts {
    pub fn total(&self) -> usize {
        self.coordinator
            + self.itinerant_broker
            + self.gatekeeper
            + self.representative
            + self.liaison
    }

    pub fn external_total(&self) -> usize {
        self.itinerant_broker + self.gatekeeper + self.representative + self.liaison
    }

    pub fn dominant_role(&self) -> &'static str {
        let pairs = [
            ("Liaison", self.liaison),
            ("Gatekeeper", self.gatekeeper),
            ("Representative", self.representative),
            ("Itinerant", self.itinerant_broker),
            ("Coordinator", self.coordinator),
        ];
        let mut best = ("None", 0usize);
        for (name, count) in pairs {
            if count > best.1 {
                best = (name, count);
            }
        }
        best.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PaperInterdisciplinarityEntry {
    pub rank: usize,
    pub paper_id: String,
    pub short_cite: String,
    pub title: String,
    pub year: i32,
    pub community_id: usize,
    pub reference_variety: usize,
    pub reference_balance: f64,
    pub reference_disparity: f64,
    pub rao_stirling_index: f64,
    pub cross_boundary_edge_ratio: f64,
    pub brokerage: BrokerageRoleCounts,
    pub external_brokerage_count: usize,
    pub dominant_brokerage_role: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommunityInterdisciplinaritySummary {
    pub community_id: usize,
    pub paper_count: usize,
    pub mean_rao_stirling: f64,
    pub cross_boundary_edge_pct: f64,
    pub external_brokerage_triads: usize,
    pub total_brokerage_triads: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterdisciplinarityReport {
    pub schema_version: String,
    pub horizon_year: i32,
    pub total_papers: usize,
    pub total_active_edges: usize,
    pub active_communities: usize,
    pub corpus_rao_stirling: f64,
    pub mean_paper_rao_stirling: f64,
    pub cross_community_edge_pct: f64,
    pub corpus_brokerage: BrokerageRoleCounts,
    pub external_brokerage_share_pct: f64,
    pub communities: Vec<CommunityInterdisciplinaritySummary>,
    pub top_bridge_papers: Vec<PaperInterdisciplinarityEntry>,
}

fn compute_rao_stirling_components(
    counts: &BTreeMap<usize, usize>,
    disparity: &[Vec<f64>],
) -> (usize, f64, f64, f64) {
    let total: usize = counts.values().sum();
    let variety = counts.len();
    if total == 0 || variety == 0 {
        return (0, 0.0, 0.0, 0.0);
    }

    let total_f = total as f64;
    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(variety);
    let mut shannon = 0.0f64;
    for (&c, &cnt) in counts {
        let p = (cnt as f64) / total_f;
        if p > 0.0 {
            shannon -= p * p.ln();
            probs.push((c, p));
        }
    }

    let balance = if variety > 1 {
        (shannon / (variety as f64).ln()).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut rao = 0.0f64;
    let mut pair_disp_sum = 0.0f64;
    let mut pair_count = 0usize;
    for i in 0..probs.len() {
        for j in (i + 1)..probs.len() {
            let (ci, pi) = probs[i];
            let (cj, pj) = probs[j];
            let d_ij = disparity
                .get(ci)
                .and_then(|row| row.get(cj))
                .copied()
                .unwrap_or(1.0);
            // Symmetric sum over ordered pairs (i != j) gives 2 * d_ij * p_i * p_j
            rao += 2.0 * d_ij * pi * pj;
            pair_disp_sum += d_ij;
            pair_count += 1;
        }
    }

    let mean_disparity = if pair_count > 0 {
        pair_disp_sum / (pair_count as f64)
    } else {
        0.0
    };

    (variety, balance, mean_disparity, rao.clamp(0.0, 1.0))
}

/// Computes the Rao-Stirling interdisciplinarity diversity audit and Gould-Fernandez
/// 5-role directed structural brokerage census over the active citation graph.
pub fn compute_interdisciplinarity_audit(
    analytics: &CorpusAnalytics,
    horizon_year: i32,
    top_k: usize,
) -> InterdisciplinarityReport {
    let n = analytics.papers.len();
    let mut comm_ids: Vec<usize> = analytics.papers.iter().map(|p| p.louvain_comm).collect();
    comm_ids.sort_unstable();
    comm_ids.dedup();

    let comm_to_dense: HashMap<usize, usize> = comm_ids
        .iter()
        .enumerate()
        .map(|(dense, &orig)| (orig, dense))
        .collect();
    let num_comms = comm_ids.len();

    let node_dense_comm: Vec<usize> = analytics
        .papers
        .iter()
        .map(|p| comm_to_dense.get(&p.louvain_comm).copied().unwrap_or(0))
        .collect();

    // Build symmetric inter-community citation profile matrix M[c1][c2]
    let mut comm_matrix = vec![vec![0.0f64; num_comms]; num_comms];
    let mut edge_set: HashSet<(usize, usize)> = HashSet::with_capacity(analytics.active_edges.len());
    let mut cross_edges = 0usize;
    let mut comm_total_edges = vec![0usize; num_comms];
    let mut comm_cross_edges = vec![0usize; num_comms];

    for &(u, v) in &analytics.active_edges {
        if u >= n || v >= n || u == v {
            continue;
        }
        edge_set.insert((u, v));
        let cu = node_dense_comm[u];
        let cv = node_dense_comm[v];
        if cu < num_comms && cv < num_comms {
            comm_matrix[cu][cv] += 1.0;
            comm_matrix[cv][cu] += 1.0;
            comm_total_edges[cu] += 1;
            comm_total_edges[cv] += 1;
            if cu != cv {
                cross_edges += 1;
                comm_cross_edges[cu] += 1;
                comm_cross_edges[cv] += 1;
            }
        }
    }

    // Cosine disparity d_{ij} = 1 - cos(M[i], M[j]) in [0, 1], with d_{ii} = 0
    let mut disparity = vec![vec![0.0f64; num_comms]; num_comms];
    for i in 0..num_comms {
        let norm_i: f64 = comm_matrix[i].iter().map(|x| x * x).sum::<f64>().sqrt();
        for j in (i + 1)..num_comms {
            let norm_j: f64 = comm_matrix[j].iter().map(|x| x * x).sum::<f64>().sqrt();
            let d = if norm_i > 0.0 && norm_j > 0.0 {
                let dot: f64 = comm_matrix[i]
                    .iter()
                    .zip(&comm_matrix[j])
                    .map(|(a, b)| a * b)
                    .sum();
                (1.0 - (dot / (norm_i * norm_j)).clamp(0.0, 1.0)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            disparity[i][j] = d;
            disparity[j][i] = d;
        }
    }

    // Corpus-level Rao-Stirling over community paper shares
    let mut corpus_comm_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for &c in &node_dense_comm {
        *corpus_comm_counts.entry(c).or_insert(0) += 1;
    }
    let (_, _, _, corpus_rao_stirling) =
        compute_rao_stirling_components(&corpus_comm_counts, &disparity);

    // Gould-Fernandez 5-role directed brokerage census for every node b:
    // Examine all open directed 2-paths u -> b -> w with u != w and (u, w) not in E.
    // Cap per-node neighbor iteration at 256 to guarantee fast O(1) responsiveness on huge graphs.
    let mut paper_brokerage = vec![BrokerageRoleCounts::default(); n];
    let mut corpus_brokerage = BrokerageRoleCounts::default();

    for b in 0..n {
        let g_b = node_dense_comm[b];
        let in_nbrs = &analytics.in_adj[b];
        let out_nbrs = &analytics.out_adj[b];
        if in_nbrs.is_empty() || out_nbrs.is_empty() {
            continue;
        }
        let in_slice = &in_nbrs[..in_nbrs.len().min(256)];
        let out_slice = &out_nbrs[..out_nbrs.len().min(256)];
        let br = &mut paper_brokerage[b];
        for &u in in_slice {
            if u >= n || u == b {
                continue;
            }
            let g_u = node_dense_comm[u];
            for &w in out_slice {
                if w >= n || w == b || w == u || edge_set.contains(&(u, w)) {
                    continue;
                }
                let g_w = node_dense_comm[w];
                if g_u == g_b && g_b == g_w {
                    br.coordinator += 1;
                    corpus_brokerage.coordinator += 1;
                } else if g_u == g_w && g_u != g_b {
                    br.itinerant_broker += 1;
                    corpus_brokerage.itinerant_broker += 1;
                } else if g_u != g_b && g_b == g_w {
                    br.gatekeeper += 1;
                    corpus_brokerage.gatekeeper += 1;
                } else if g_u == g_b && g_b != g_w {
                    br.representative += 1;
                    corpus_brokerage.representative += 1;
                } else {
                    br.liaison += 1;
                    corpus_brokerage.liaison += 1;
                }
            }
        }
    }

    // Per-paper Rao-Stirling (over cited + citing community neighborhood) & cross-boundary ratio
    let mut entries: Vec<PaperInterdisciplinarityEntry> = Vec::with_capacity(n);
    let mut rao_sum = 0.0f64;
    let mut comm_rao_sum = vec![0.0f64; num_comms];
    let mut comm_paper_cnt = vec![0usize; num_comms];
    let mut comm_ext_brokerage = vec![0usize; num_comms];
    let mut comm_tot_brokerage = vec![0usize; num_comms];

    for (i, pm) in analytics.papers.iter().enumerate() {
        let g_i = node_dense_comm[i];
        let mut ref_comms: BTreeMap<usize, usize> = BTreeMap::new();
        let mut total_incident = 0usize;
        let mut cross_incident = 0usize;

        for &target in &analytics.out_adj[i] {
            if target < n && target != i {
                let g_t = node_dense_comm[target];
                *ref_comms.entry(g_t).or_insert(0) += 1;
                total_incident += 1;
                if g_t != g_i {
                    cross_incident += 1;
                }
            }
        }
        // If a root paper has no outgoing references inside the corpus, use incoming citers for diversity
        if ref_comms.is_empty() {
            for &src in &analytics.in_adj[i] {
                if src < n && src != i {
                    let g_s = node_dense_comm[src];
                    *ref_comms.entry(g_s).or_insert(0) += 1;
                }
            }
        }
        for &src in &analytics.in_adj[i] {
            if src < n && src != i {
                total_incident += 1;
                if node_dense_comm[src] != g_i {
                    cross_incident += 1;
                }
            }
        }

        let (variety, balance, mean_disp, rao) =
            compute_rao_stirling_components(&ref_comms, &disparity);
        let cross_ratio = if total_incident > 0 {
            (cross_incident as f64) / (total_incident as f64)
        } else {
            0.0
        };

        let br = paper_brokerage[i].clone();
        let ext_br = br.external_total();
        let dom = br.dominant_role().to_string();

        rao_sum += rao;
        if g_i < num_comms {
            comm_rao_sum[g_i] += rao;
            comm_paper_cnt[g_i] += 1;
            comm_ext_brokerage[g_i] += ext_br;
            comm_tot_brokerage[g_i] += br.total();
        }

        entries.push(PaperInterdisciplinarityEntry {
            rank: 0,
            paper_id: pm.record.id.clone(),
            short_cite: pm.record.short_cite(),
            title: pm.record.title.clone(),
            year: pm.record.year,
            community_id: pm.louvain_comm,
            reference_variety: variety,
            reference_balance: balance,
            reference_disparity: mean_disp,
            rao_stirling_index: rao,
            cross_boundary_edge_ratio: cross_ratio,
            brokerage: br,
            external_brokerage_count: ext_br,
            dominant_brokerage_role: dom,
        });
    }

    entries.sort_by(|a, b| {
        b.rao_stirling_index
            .partial_cmp(&a.rao_stirling_index)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.external_brokerage_count.cmp(&a.external_brokerage_count))
            .then_with(|| a.paper_id.cmp(&b.paper_id))
    });
    entries.truncate(top_k.max(1));
    for (idx, e) in entries.iter_mut().enumerate() {
        e.rank = idx + 1;
    }

    let mut communities: Vec<CommunityInterdisciplinaritySummary> = (0..num_comms)
        .map(|dense| {
            let cnt = comm_paper_cnt[dense];
            let mean_rs = if cnt > 0 {
                comm_rao_sum[dense] / (cnt as f64)
            } else {
                0.0
            };
            let cross_pct = if comm_total_edges[dense] > 0 {
                100.0 * (comm_cross_edges[dense] as f64) / (comm_total_edges[dense] as f64)
            } else {
                0.0
            };
            CommunityInterdisciplinaritySummary {
                community_id: comm_ids[dense],
                paper_count: cnt,
                mean_rao_stirling: mean_rs,
                cross_boundary_edge_pct: cross_pct,
                external_brokerage_triads: comm_ext_brokerage[dense],
                total_brokerage_triads: comm_tot_brokerage[dense],
            }
        })
        .collect();
    communities.sort_by(|a, b| {
        b.paper_count
            .cmp(&a.paper_count)
            .then_with(|| a.community_id.cmp(&b.community_id))
    });

    let mean_paper_rao_stirling = if n > 0 { rao_sum / (n as f64) } else { 0.0 };
    let cross_community_edge_pct = if !analytics.active_edges.is_empty() {
        100.0 * (cross_edges as f64) / (analytics.active_edges.len() as f64)
    } else {
        0.0
    };
    let tot_br = corpus_brokerage.total();
    let external_brokerage_share_pct = if tot_br > 0 {
        100.0 * (corpus_brokerage.external_total() as f64) / (tot_br as f64)
    } else {
        0.0
    };

    InterdisciplinarityReport {
        schema_version: "1.0.0".to_string(),
        horizon_year,
        total_papers: n,
        total_active_edges: analytics.active_edges.len(),
        active_communities: num_comms,
        corpus_rao_stirling,
        mean_paper_rao_stirling,
        cross_community_edge_pct,
        corpus_brokerage,
        external_brokerage_share_pct,
        communities,
        top_bridge_papers: entries,
    }
}

pub fn export_interdisciplinarity_json(
    report: &InterdisciplinarityReport,
    path: &Path,
) -> Result<(), String> {
    let txt = serde_json::to_string_pretty(report)
        .map_err(|e| format!("Failed to serialize interdisciplinarity JSON: {e}"))?;
    fs::write(path, txt)
        .map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

pub fn export_interdisciplinarity_csv(
    report: &InterdisciplinarityReport,
    path: &Path,
) -> Result<(), String> {
    let mut out = String::from(
        "rank,paper_id,short_cite,title,year,community_id,reference_variety,reference_balance,reference_disparity,rao_stirling_index,cross_boundary_edge_ratio,coordinator,itinerant_broker,gatekeeper,representative,liaison,external_brokerage_count,dominant_brokerage_role\n",
    );
    for p in &report.top_bridge_papers {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{:.4},{:.4},{:.4},{:.4},{},{},{},{},{},{},{}\n",
            p.rank,
            csv_escape(&p.paper_id),
            csv_escape(&p.short_cite),
            csv_escape(&p.title),
            p.year,
            p.community_id,
            p.reference_variety,
            p.reference_balance,
            p.reference_disparity,
            p.rao_stirling_index,
            p.cross_boundary_edge_ratio,
            p.brokerage.coordinator,
            p.brokerage.itinerant_broker,
            p.brokerage.gatekeeper,
            p.brokerage.representative,
            p.brokerage.liaison,
            p.external_brokerage_count,
            csv_escape(&p.dominant_brokerage_role),
        ));
    }
    fs::write(path, out)
        .map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytics::compute_corpus_analytics;
    use crate::corpus::build_empirical_corpus;
    use crate::models::{AnalyticsParams, CitationEdge};

    #[test]
    fn interdisciplinarity_audit_on_builtin_corpus_is_bounded_and_coherent() {
        let (papers, edges) = build_empirical_corpus();
        let params = AnalyticsParams::default();
        let analytics = compute_corpus_analytics(&papers, &edges, &params);
        let report = compute_interdisciplinarity_audit(&analytics, params.horizon_year, 15);

        assert_eq!(report.total_papers, 47);
        assert!(report.active_communities >= 2);
        assert!(report.corpus_rao_stirling > 0.0 && report.corpus_rao_stirling <= 1.0);
        assert!(report.mean_paper_rao_stirling >= 0.0 && report.mean_paper_rao_stirling <= 1.0);
        assert!(report.cross_community_edge_pct >= 0.0 && report.cross_community_edge_pct <= 100.0);
        assert!(report.corpus_brokerage.total() > 0);
        assert!(!report.top_bridge_papers.is_empty());
        assert_eq!(report.top_bridge_papers[0].rank, 1);

        // Verify descending Rao-Stirling ordering
        for w in report.top_bridge_papers.windows(2) {
            assert!(w[0].rao_stirling_index >= w[1].rao_stirling_index - 1e-12);
        }
    }

    #[test]
    fn gould_fernandez_five_roles_classify_exact_open_triads() {
        let (template_papers, _) = build_empirical_corpus();
        let base = template_papers[0].clone();
        let mk_paper = |id: &str, year: i32| {
            let mut p = base.clone();
            p.id = id.to_string();
            p.title = format!("Paper {id}");
            p.year = year;
            p
        };
        let papers = vec![
            mk_paper("P0", 2022),
            mk_paper("P1", 2021),
            mk_paper("P2", 2020),
        ];
        let edges = vec![
            CitationEdge {
                source: "P0".to_string(),
                target: "P1".to_string(),
                provenance: "test".to_string(),
            },
            CitationEdge {
                source: "P1".to_string(),
                target: "P2".to_string(),
                provenance: "test".to_string(),
            },
        ];
        let params = AnalyticsParams::default();
        let mut analytics = compute_corpus_analytics(&papers, &edges, &params);
        // Assign distinct communities: P0 -> comm 0, P1 -> comm 1, P2 -> comm 2 => Liaison for P1
        analytics.papers[0].louvain_comm = 0;
        analytics.papers[1].louvain_comm = 1;
        analytics.papers[2].louvain_comm = 2;

        let report = compute_interdisciplinarity_audit(&analytics, 2026, 5);
        assert_eq!(report.corpus_brokerage.liaison, 1);
        assert_eq!(report.corpus_brokerage.coordinator, 0);
        assert_eq!(report.corpus_brokerage.external_total(), 1);
        assert!((report.external_brokerage_share_pct - 100.0).abs() < 1e-9);
    }

    #[test]
    fn interdisciplinarity_exports_json_and_csv_roundtrip() {
        let (papers, edges) = build_empirical_corpus();
        let params = AnalyticsParams::default();
        let analytics = compute_corpus_analytics(&papers, &edges, &params);
        let report = compute_interdisciplinarity_audit(&analytics, 2026, 10);

        let tmp = std::env::temp_dir().join(format!(
            "cit_atlas_interdisc_test_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp);
        let jp = tmp.join("interdisc.json");
        let cp = tmp.join("interdisc.csv");
        export_interdisciplinarity_json(&report, &jp).expect("json export");
        export_interdisciplinarity_csv(&report, &cp).expect("csv export");
        let jtxt = fs::read_to_string(&jp).expect("read json");
        let ctxt = fs::read_to_string(&cp).expect("read csv");
        assert!(jtxt.contains("\"corpus_rao_stirling\""));
        assert!(ctxt.starts_with("rank,paper_id,short_cite,title,"));
        let _ = fs::remove_dir_all(&tmp);
    }
}
