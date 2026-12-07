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

//! Co-Authorship Collaboration Network, Newman (2001/2002) Topology & Team-Size Disruption Audit:
//! - Constructs the undirected co-authorship graph with Newman (2001) hyperbolic fractional
//!   edge weights w_ij = sum_p 1 / (k_p - 1) for multi-author papers (k_p >= 2).
//! - Computes Giant Connected Component (GCC) fraction, exact global transitivity (3T / W),
//!   mean local clustering, and Newman (2002) degree assortativity r.
//! - Stratifies papers by team size (Solo, Small 2-3, Medium 4-6, Large 7+) to evaluate the
//!   Wu, Wang & Evans (2019) small-vs-large team Disruption Index (CD) gap.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::export::csv_escape;
use crate::models::CorpusAnalytics;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeamSizeStratum {
    pub label: String,
    pub paper_count: usize,
    pub share_pct: f64,
    pub mean_citations: f64,
    pub mean_disruption_cd: f64,
    pub mean_disruption_cd5: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthorCollaborationEntry {
    pub rank: usize,
    pub author: String,
    pub papers: usize,
    pub fractional_papers: f64,
    pub solo_papers: usize,
    pub coauthor_degree: usize,
    pub newman_weighted_degree: f64,
    pub local_clustering: f64,
    pub mean_citations: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollaborationAuditReport {
    pub horizon_year: i32,
    pub papers_evaluated: usize,
    pub unique_authors: usize,
    pub collaboration_edges: usize,
    pub mean_team_size: f64,
    pub multi_author_pct: f64,
    pub connected_components: usize,
    pub giant_component_size: usize,
    pub giant_component_pct: f64,
    pub mean_coauthor_degree: f64,
    pub global_transitivity: f64,
    pub mean_local_clustering: f64,
    pub degree_assortativity_r: f64,
    pub small_vs_large_disruption_gap: f64,
    pub strata: Vec<TeamSizeStratum>,
    pub top_authors: Vec<AuthorCollaborationEntry>,
}

fn parse_paper_authors(raw: &str) -> Vec<(String, String)> {
    let delim = if raw.contains(';') { ';' } else { ',' };
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for piece in raw.split(delim) {
        let trimmed = piece.trim().trim_end_matches('.');
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower == "et al" || lower == "et al." || lower == "and others" {
            continue;
        }
        let cleaned = trimmed
            .strip_prefix("and ")
            .or_else(|| trimmed.strip_prefix("& "))
            .unwrap_or(trimmed)
            .trim();
        if cleaned.is_empty() {
            continue;
        }
        let norm_key = cleaned.to_ascii_lowercase();
        if seen.insert(norm_key.clone()) {
            out.push((norm_key, cleaned.to_string()));
        }
    }
    out
}

fn team_stratum_idx(team_size: usize) -> usize {
    match team_size {
        0 | 1 => 0,
        2..=3 => 1,
        4..=6 => 2,
        _ => 3,
    }
}

/// Computes the Co-Authorship Collaboration Network & Team-Size Disruption Audit
/// over `analytics.papers`.
pub fn compute_collaboration_audit(
    analytics: &CorpusAnalytics,
    horizon_year: i32,
    top_k: usize,
) -> CollaborationAuditReport {
    let n_papers = analytics.papers.len();
    let mut author_to_idx: HashMap<String, usize> = HashMap::new();
    let mut author_names: Vec<String> = Vec::new();
    let mut author_papers: Vec<usize> = Vec::new();
    let mut author_frac_papers: Vec<f64> = Vec::new();
    let mut author_solo_papers: Vec<usize> = Vec::new();
    let mut author_cites_sum: Vec<f64> = Vec::new();

    // Undirected weighted edges keyed by (min(u,v), max(u,v)) -> (coauthor_papers, newman_weight)
    let mut edge_weights: BTreeMap<(usize, usize), (usize, f64)> = BTreeMap::new();

    let mut total_authors_across_papers = 0usize;
    let mut multi_author_papers = 0usize;

    // 4 strata: Solo (1), Small (2-3), Medium (4-6), Large (7+)
    let mut stratum_counts = [0usize; 4];
    let mut stratum_cites = [0.0_f64; 4];
    let mut stratum_cd = [0.0_f64; 4];
    let mut stratum_cd5 = [0.0_f64; 4];

    for p in &analytics.papers {
        let parsed = parse_paper_authors(&p.record.authors);
        let k = parsed.len().max(1);
        total_authors_across_papers += k;
        if k >= 2 {
            multi_author_papers += 1;
        }

        let s_idx = team_stratum_idx(k);
        let cites = p.in_deg as f64;
        stratum_counts[s_idx] += 1;
        stratum_cites[s_idx] += cites;
        stratum_cd[s_idx] += p.disruption_cd;
        stratum_cd5[s_idx] += p.disruption_cd5;

        let mut ids = Vec::with_capacity(parsed.len());
        for (norm_key, display_name) in parsed {
            let idx = if let Some(&existing) = author_to_idx.get(&norm_key) {
                existing
            } else {
                let next = author_names.len();
                author_to_idx.insert(norm_key, next);
                author_names.push(display_name);
                author_papers.push(0);
                author_frac_papers.push(0.0);
                author_solo_papers.push(0);
                author_cites_sum.push(0.0);
                next
            };
            ids.push(idx);
        }

        let m = ids.len();
        if m == 0 {
            continue;
        }
        let frac = 1.0 / (m as f64);
        for &u in &ids {
            author_papers[u] += 1;
            author_frac_papers[u] += frac;
            if m == 1 {
                author_solo_papers[u] += 1;
            }
            author_cites_sum[u] += cites;
        }

        if m >= 2 {
            let newman_inc = 1.0 / ((m - 1) as f64);
            for i in 0..m {
                for j in (i + 1)..m {
                    let (a, b) = if ids[i] < ids[j] {
                        (ids[i], ids[j])
                    } else {
                        (ids[j], ids[i])
                    };
                    let entry = edge_weights.entry((a, b)).or_insert((0, 0.0));
                    entry.0 += 1;
                    entry.1 += newman_inc;
                }
            }
        }
    }

    let n_authors = author_names.len();
    let n_edges = edge_weights.len();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_authors];
    let mut adj_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n_authors];
    let mut weighted_deg = vec![0.0_f64; n_authors];

    for (&(u, v), &(_, w)) in &edge_weights {
        adj[u].push((v, w));
        adj[v].push((u, w));
        adj_sets[u].insert(v);
        adj_sets[v].insert(u);
        weighted_deg[u] += w;
        weighted_deg[v] += w;
    }

    // Connected components & Giant Connected Component (GCC)
    let mut visited = vec![false; n_authors];
    let mut components = 0usize;
    let mut gcc_size = 0usize;
    let mut queue = VecDeque::new();
    for start in 0..n_authors {
        if visited[start] {
            continue;
        }
        components += 1;
        visited[start] = true;
        queue.push_back(start);
        let mut comp_sz = 0usize;
        while let Some(u) = queue.pop_front() {
            comp_sz += 1;
            for &(v, _) in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        if comp_sz > gcc_size {
            gcc_size = comp_sz;
        }
    }

    // Exact global transitivity and local clustering coefficients
    let mut total_closed_triples = 0u64;
    let mut total_open_triples = 0u64;
    let mut local_clustering = vec![0.0_f64; n_authors];
    let mut clusterable_nodes = 0usize;

    for u in 0..n_authors {
        let deg = adj[u].len();
        if deg < 2 {
            continue;
        }
        clusterable_nodes += 1;
        let possible = (deg * (deg - 1)) / 2;
        total_open_triples += possible as u64;
        let mut closed = 0usize;
        for i in 0..deg {
            let v = adj[u][i].0;
            for j in (i + 1)..deg {
                let w = adj[u][j].0;
                if adj_sets[v].contains(&w) {
                    closed += 1;
                }
            }
        }
        total_closed_triples += closed as u64;
        local_clustering[u] = closed as f64 / possible as f64;
    }

    let global_transitivity = if total_open_triples > 0 {
        total_closed_triples as f64 / total_open_triples as f64
    } else {
        0.0
    };
    let mean_local_clustering = if clusterable_nodes > 0 {
        local_clustering.iter().sum::<f64>() / clusterable_nodes as f64
    } else {
        0.0
    };

    // Newman (2002) degree assortativity r over undirected edges
    let degree_assortativity_r = if n_edges > 0 {
        let m_inv = 1.0 / (n_edges as f64);
        let mut sum_prod = 0.0;
        let mut sum_half = 0.0;
        let mut sum_sq_half = 0.0;
        for &(u, v) in edge_weights.keys() {
            let du = adj[u].len() as f64;
            let dv = adj[v].len() as f64;
            sum_prod += du * dv;
            sum_half += 0.5 * (du + dv);
            sum_sq_half += 0.5 * (du * du + dv * dv);
        }
        let num = m_inv * sum_prod - (m_inv * sum_half).powi(2);
        let den = m_inv * sum_sq_half - (m_inv * sum_half).powi(2);
        if den.abs() > 1e-12 {
            (num / den).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let labels = ["Solo (1)", "Small (2-3)", "Medium (4-6)", "Large (7+)"];
    let mut strata = Vec::with_capacity(4);
    for idx in 0..4 {
        let cnt = stratum_counts[idx];
        let denom = (cnt.max(1)) as f64;
        strata.push(TeamSizeStratum {
            label: labels[idx].to_string(),
            paper_count: cnt,
            share_pct: if n_papers > 0 {
                100.0 * cnt as f64 / n_papers as f64
            } else {
                0.0
            },
            mean_citations: if cnt > 0 { stratum_cites[idx] / denom } else { 0.0 },
            mean_disruption_cd: if cnt > 0 { stratum_cd[idx] / denom } else { 0.0 },
            mean_disruption_cd5: if cnt > 0 { stratum_cd5[idx] / denom } else { 0.0 },
        });
    }

    let small_cnt = stratum_counts[0] + stratum_counts[1];
    let large_cnt = stratum_counts[2] + stratum_counts[3];
    let small_cd = if small_cnt > 0 {
        (stratum_cd[0] + stratum_cd[1]) / small_cnt as f64
    } else {
        0.0
    };
    let large_cd = if large_cnt > 0 {
        (stratum_cd[2] + stratum_cd[3]) / large_cnt as f64
    } else {
        0.0
    };
    let small_vs_large_disruption_gap = if small_cnt > 0 && large_cnt > 0 {
        small_cd - large_cd
    } else {
        0.0
    };

    let mut author_entries: Vec<AuthorCollaborationEntry> = (0..n_authors)
        .map(|u| {
            let p_cnt = author_papers[u];
            AuthorCollaborationEntry {
                rank: 0,
                author: author_names[u].clone(),
                papers: p_cnt,
                fractional_papers: author_frac_papers[u],
                solo_papers: author_solo_papers[u],
                coauthor_degree: adj[u].len(),
                newman_weighted_degree: weighted_deg[u],
                local_clustering: local_clustering[u],
                mean_citations: if p_cnt > 0 {
                    author_cites_sum[u] / p_cnt as f64
                } else {
                    0.0
                },
            }
        })
        .collect();

    author_entries.sort_by(|a, b| {
        b.newman_weighted_degree
            .total_cmp(&a.newman_weighted_degree)
            .then_with(|| b.coauthor_degree.cmp(&a.coauthor_degree))
            .then_with(|| b.papers.cmp(&a.papers))
            .then_with(|| a.author.cmp(&b.author))
    });
    if top_k > 0 && author_entries.len() > top_k {
        author_entries.truncate(top_k);
    }
    for (i, entry) in author_entries.iter_mut().enumerate() {
        entry.rank = i + 1;
    }

    CollaborationAuditReport {
        horizon_year,
        papers_evaluated: n_papers,
        unique_authors: n_authors,
        collaboration_edges: n_edges,
        mean_team_size: if n_papers > 0 {
            total_authors_across_papers as f64 / n_papers as f64
        } else {
            0.0
        },
        multi_author_pct: if n_papers > 0 {
            100.0 * multi_author_papers as f64 / n_papers as f64
        } else {
            0.0
        },
        connected_components: components,
        giant_component_size: gcc_size,
        giant_component_pct: if n_authors > 0 {
            100.0 * gcc_size as f64 / n_authors as f64
        } else {
            0.0
        },
        mean_coauthor_degree: if n_authors > 0 {
            (2 * n_edges) as f64 / n_authors as f64
        } else {
            0.0
        },
        global_transitivity,
        mean_local_clustering,
        degree_assortativity_r,
        small_vs_large_disruption_gap,
        strata,
        top_authors: author_entries,
    }
}

pub fn format_collaboration_audit_csv(report: &CollaborationAuditReport) -> String {
    let mut out = String::from(
        "rank,author,papers,fractional_papers,solo_papers,coauthor_degree,newman_weighted_degree,local_clustering,mean_citations\n",
    );
    for a in &report.top_authors {
        out.push_str(&format!(
            "{},{},{},{:.4},{},{},{:.4},{:.4},{:.2}\n",
            a.rank,
            csv_escape(&a.author),
            a.papers,
            a.fractional_papers,
            a.solo_papers,
            a.coauthor_degree,
            a.newman_weighted_degree,
            a.local_clustering,
            a.mean_citations,
        ));
    }
    out
}

pub fn export_collaboration_audit_json(
    report: &CollaborationAuditReport,
    path: &Path,
) -> Result<(), String> {
    let json = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
    fs::write(path, json).map_err(|e| e.to_string())
}

pub fn export_collaboration_audit_csv(
    report: &CollaborationAuditReport,
    path: &Path,
) -> Result<(), String> {
    fs::write(path, format_collaboration_audit_csv(report)).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytics::compute_corpus_analytics;
    use crate::corpus::build_empirical_corpus;
    use crate::models::{AnalyticsParams, CitationEdge};

    #[test]
    fn clique_coauthorship_yields_unit_transitivity_and_newman_weights() {
        let (template_papers, _) = build_empirical_corpus();
        let base = template_papers[0].clone();
        let mut p1 = base.clone();
        p1.id = "p1".to_string();
        p1.title = "Paper 1".to_string();
        p1.authors = "Alice, Bob, Carol".to_string();
        p1.year = 2020;
        let mut p2 = base;
        p2.id = "p2".to_string();
        p2.title = "Paper 2".to_string();
        p2.authors = "Alice, Bob".to_string();
        p2.year = 2021;
        let edges = vec![CitationEdge {
            source: "p2".to_string(),
            target: "p1".to_string(),
            provenance: "test".to_string(),
        }];
        let analytics = compute_corpus_analytics(&[p1, p2], &edges, &AnalyticsParams::default());
        let rep = compute_collaboration_audit(&analytics, 2026, 10);
        assert_eq!(rep.unique_authors, 3);
        assert_eq!(rep.collaboration_edges, 3);
        assert_eq!(rep.connected_components, 1);
        assert!((rep.global_transitivity - 1.0).abs() < 1e-9);
        // Alice has edge (Alice,Bob) weight 0.5 + 1.0 = 1.5 and (Alice,Carol) weight 0.5 => total 2.0
        let alice = rep
            .top_authors
            .iter()
            .find(|a| a.author == "Alice")
            .expect("Alice in top authors");
        assert!((alice.newman_weighted_degree - 2.0).abs() < 1e-9);
    }

    #[test]
    fn builtin_corpus_collaboration_audit_satisfies_invariants() {
        let (papers, edges) = build_empirical_corpus();
        let analytics = compute_corpus_analytics(&papers, &edges, &AnalyticsParams::default());
        let rep = compute_collaboration_audit(&analytics, 2026, 15);
        assert_eq!(rep.papers_evaluated, analytics.papers.len());
        assert!(rep.unique_authors >= 20);
        assert!(rep.giant_component_pct > 0.0 && rep.giant_component_pct <= 100.0);
        assert!(rep.global_transitivity >= 0.0 && rep.global_transitivity <= 1.0);
        assert!(rep.degree_assortativity_r >= -1.0 && rep.degree_assortativity_r <= 1.0);
        let stratum_sum: usize = rep.strata.iter().map(|s| s.paper_count).sum();
        assert_eq!(stratum_sum, rep.papers_evaluated);

        let csv = format_collaboration_audit_csv(&rep);
        assert!(csv.starts_with("rank,author,papers,fractional_papers,"));
        assert!(csv.lines().count() >= 2);
    }
}
