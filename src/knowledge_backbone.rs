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

//! Hummon–Doreian (1989) Search Path Count (`SPC`) Main Path Analysis,
//! Reference Publication Year Spectroscopy (`RPYS`, Marx et al. 2014),
//! and Sparse Co-Citation / Bibliographic Coupling (Salton's Cosine & Jaccard).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::export::csv_escape;
use crate::models::CorpusAnalytics;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MainPathNodeStep {
    pub step: usize,
    pub paper_id: String,
    pub short_cite: String,
    pub title: String,
    pub year: i32,
    pub discipline: String,
    pub n_minus: f64,
    pub n_plus: f64,
    pub incoming_spc: f64,
    pub incoming_spc_norm: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpcKnowledgeEdge {
    pub from_id: String,
    pub from_cite: String,
    pub from_year: i32,
    pub to_id: String,
    pub to_cite: String,
    pub to_year: i32,
    pub cross_discipline: bool,
    pub spc: f64,
    pub spc_norm: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RpysYearPoint {
    pub year: i32,
    pub citations_received: usize,
    pub cited_papers: usize,
    pub median_5yr: f64,
    pub deviation_5yr: f64,
    pub top_cited_paper_id: String,
    pub top_cited_paper_cite: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PaperPairSimilarity {
    pub paper_a_id: String,
    pub paper_a_cite: String,
    pub paper_a_disc: String,
    pub paper_b_id: String,
    pub paper_b_cite: String,
    pub paper_b_disc: String,
    pub shared_count: usize,
    pub deg_a: usize,
    pub deg_b: usize,
    pub salton_cosine: f64,
    pub jaccard: f64,
    pub cross_discipline: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackboneAnalysisReport {
    pub schema_version: String,
    pub total_papers: usize,
    pub dag_edges_used: usize,
    pub cycles_broken: usize,
    pub source_count: usize,
    pub sink_count: usize,
    pub total_source_to_sink_paths: f64,
    pub global_main_path: Vec<MainPathNodeStep>,
    pub key_route_main_path: Vec<MainPathNodeStep>,
    pub top_spc_edges: Vec<SpcKnowledgeEdge>,
    pub rpys_series: Vec<RpysYearPoint>,
    pub rpys_landmark_peaks: Vec<RpysYearPoint>,
    pub top_bibliographic_coupling: Vec<PaperPairSimilarity>,
    pub top_co_citation: Vec<PaperPairSimilarity>,
}

/// Compute exact O(V + E) Batagelj (2003) Search Path Count (`SPC`), Global & Key-Route Main Paths,
/// 5-year median-deviation Reference Publication Year Spectroscopy (`RPYS`), and sparse
/// Bibliographic Coupling & Co-Citation Salton cosine / Jaccard tables.
pub fn compute_knowledge_backbone(
    analytics: &CorpusAnalytics,
    top_k: usize,
) -> BackboneAnalysisReport {
    let n = analytics.papers.len();
    let k_limit = top_k.clamp(1, 50);

    if n == 0 {
        return BackboneAnalysisReport {
            schema_version: "1.0".to_string(),
            total_papers: 0,
            dag_edges_used: 0,
            cycles_broken: 0,
            source_count: 0,
            sink_count: 0,
            total_source_to_sink_paths: 0.0,
            global_main_path: Vec::new(),
            key_route_main_path: Vec::new(),
            top_spc_edges: Vec::new(),
            rpys_series: Vec::new(),
            rpys_landmark_peaks: Vec::new(),
            top_bibliographic_coupling: Vec::new(),
            top_co_citation: Vec::new(),
        };
    }

    // 1. Build chronological knowledge-flow DAG (cited `v` -> citer `u`), breaking rare same-year
    //    or anachronistic edges deterministically via (year, idx) ordering so the graph is strictly acyclic.
    let mut topo_order: Vec<usize> = (0..n).collect();
    topo_order.sort_by_key(|&i| (analytics.papers[i].record.year, i));
    let mut topo_rank = vec![0usize; n];
    for (r, &idx) in topo_order.iter().enumerate() {
        topo_rank[idx] = r;
    }

    let mut flow_out = vec![Vec::<usize>::new(); n];
    let mut flow_in = vec![Vec::<usize>::new(); n];
    let mut dag_edges_used = 0usize;
    let mut cycles_broken = 0usize;

    for &(citer_u, cited_v) in &analytics.active_edges {
        if citer_u == cited_v {
            cycles_broken += 1;
            continue;
        }
        if topo_rank[cited_v] < topo_rank[citer_u] {
            flow_out[cited_v].push(citer_u);
            flow_in[citer_u].push(cited_v);
            dag_edges_used += 1;
        } else {
            cycles_broken += 1;
        }
    }

    let mut source_count = 0usize;
    let mut sink_count = 0usize;
    let mut n_minus = vec![0.0_f64; n];
    let mut n_plus = vec![0.0_f64; n];

    // Forward topological pass: N^-(v) = paths from sources to v
    for &v in &topo_order {
        if flow_in[v].is_empty() {
            source_count += 1;
            n_minus[v] = 1.0;
        } else {
            let sum_in: f64 = flow_in[v].iter().map(|&pred| n_minus[pred]).sum();
            n_minus[v] = sum_in;
        }
    }

    // Reverse topological pass: N^+(v) = paths from v to sinks
    for &v in topo_order.iter().rev() {
        if flow_out[v].is_empty() {
            sink_count += 1;
            n_plus[v] = 1.0;
        } else {
            let sum_out: f64 = flow_out[v].iter().map(|&succ| n_plus[succ]).sum();
            n_plus[v] = sum_out;
        }
    }

    let total_paths: f64 = (0..n)
        .filter(|&v| flow_in[v].is_empty())
        .map(|v| n_plus[v])
        .sum();
    let norm_denom = if total_paths > 0.0 { total_paths } else { 1.0 };

    // Edge SPC values: spc(v -> u) = N^-(v) * N^+(u)
    let mut spc_edges: Vec<(usize, usize, f64)> = Vec::with_capacity(dag_edges_used);
    for (v, succs) in flow_out.iter().enumerate() {
        for &u in succs {
            let spc = n_minus[v] * n_plus[u];
            spc_edges.push((v, u, spc));
        }
    }
    spc_edges.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    let top_spc_edges: Vec<SpcKnowledgeEdge> = spc_edges
        .iter()
        .take(k_limit)
        .map(|&(v, u, spc)| {
            let pv = &analytics.papers[v].record;
            let pu = &analytics.papers[u].record;
            SpcKnowledgeEdge {
                from_id: pv.id.clone(),
                from_cite: pv.short_cite(),
                from_year: pv.year,
                to_id: pu.id.clone(),
                to_cite: pu.short_cite(),
                to_year: pu.year,
                cross_discipline: pv.disc != pu.disc,
                spc,
                spc_norm: spc / norm_denom,
            }
        })
        .collect();

    // 2. Global Main Path (exact DP maximizing total cumulative SPC along a source-to-sink path)
    let global_main_path = extract_global_main_path(
        analytics,
        &topo_order,
        &flow_in,
        &flow_out,
        &n_minus,
        &n_plus,
        norm_denom,
    );

    // 3. Key-Route Main Path (Liu & Lu 2012): start from highest-SPC edge, extend backward & forward
    let key_route_main_path = extract_key_route_main_path(
        analytics,
        &spc_edges,
        &flow_in,
        &flow_out,
        &n_minus,
        &n_plus,
        norm_denom,
    );

    // 4. Reference Publication Year Spectroscopy (RPYS, Marx et al. 2014)
    let (rpys_series, rpys_landmark_peaks) = compute_rpys(analytics, k_limit);

    // 5. Sparse Bibliographic Coupling (shared out_adj references) & Co-Citation (shared in_adj citers)
    let top_bibliographic_coupling =
        compute_sparse_pair_similarity(analytics, &analytics.out_adj, &analytics.in_adj, k_limit);
    let top_co_citation =
        compute_sparse_pair_similarity(analytics, &analytics.in_adj, &analytics.out_adj, k_limit);

    BackboneAnalysisReport {
        schema_version: "1.0".to_string(),
        total_papers: n,
        dag_edges_used,
        cycles_broken,
        source_count,
        sink_count,
        total_source_to_sink_paths: total_paths,
        global_main_path,
        key_route_main_path,
        top_spc_edges,
        rpys_series,
        rpys_landmark_peaks,
        top_bibliographic_coupling,
        top_co_citation,
    }
}

fn make_step(
    analytics: &CorpusAnalytics,
    step: usize,
    idx: usize,
    n_minus: &[f64],
    n_plus: &[f64],
    incoming_spc: f64,
    norm_denom: f64,
) -> MainPathNodeStep {
    let rec = &analytics.papers[idx].record;
    MainPathNodeStep {
        step,
        paper_id: rec.id.clone(),
        short_cite: rec.short_cite(),
        title: rec.title.clone(),
        year: rec.year,
        discipline: rec.disc.code().to_string(),
        n_minus: n_minus[idx],
        n_plus: n_plus[idx],
        incoming_spc,
        incoming_spc_norm: incoming_spc / norm_denom,
    }
}

fn extract_global_main_path(
    analytics: &CorpusAnalytics,
    topo_order: &[usize],
    flow_in: &[Vec<usize>],
    flow_out: &[Vec<usize>],
    n_minus: &[f64],
    n_plus: &[f64],
    norm_denom: f64,
) -> Vec<MainPathNodeStep> {
    let n = analytics.papers.len();
    if n == 0 {
        return Vec::new();
    }
    let mut best_score = vec![0.0_f64; n];
    let mut best_prev: Vec<Option<(usize, f64)>> = vec![None; n];

    for &u in topo_order {
        for &v in &flow_in[u] {
            let spc = n_minus[v] * n_plus[u];
            let cand = best_score[v] + spc;
            let replace = match best_prev[u] {
                None => true,
                Some((prev_v, _)) => cand > best_score[u] || (cand == best_score[u] && v < prev_v),
            };
            if replace {
                best_score[u] = cand;
                best_prev[u] = Some((v, spc));
            }
        }
    }

    // Select sink with highest cumulative SPC (fallback to overall best node if needed)
    let best_end = (0..n)
        .filter(|&i| flow_out[i].is_empty() && best_prev[i].is_some())
        .max_by(|&a, &b| best_score[a].total_cmp(&best_score[b]).then_with(|| b.cmp(&a)))
        .or_else(|| {
            (0..n)
                .filter(|&i| best_prev[i].is_some())
                .max_by(|&a, &b| best_score[a].total_cmp(&best_score[b]).then_with(|| b.cmp(&a)))
        });

    let Some(mut cur) = best_end else {
        return Vec::new();
    };

    let mut rev_nodes: Vec<(usize, f64)> = Vec::new();
    loop {
        if let Some((prev, edge_spc)) = best_prev[cur] {
            rev_nodes.push((cur, edge_spc));
            cur = prev;
        } else {
            rev_nodes.push((cur, 0.0));
            break;
        }
    }
    rev_nodes.reverse();

    rev_nodes
        .into_iter()
        .enumerate()
        .map(|(step_idx, (node_idx, inc_spc))| {
            make_step(
                analytics,
                step_idx + 1,
                node_idx,
                n_minus,
                n_plus,
                inc_spc,
                norm_denom,
            )
        })
        .collect()
}

fn extract_key_route_main_path(
    analytics: &CorpusAnalytics,
    spc_edges: &[(usize, usize, f64)],
    flow_in: &[Vec<usize>],
    flow_out: &[Vec<usize>],
    n_minus: &[f64],
    n_plus: &[f64],
    norm_denom: f64,
) -> Vec<MainPathNodeStep> {
    let Some(&(seed_v, seed_u, seed_spc)) = spc_edges.first() else {
        return Vec::new();
    };

    // Backward greedy max-SPC from seed_v to a source
    let mut back_rev: Vec<(usize, f64)> = Vec::new();
    let mut cur = seed_v;
    let mut guard = 0usize;
    while !flow_in[cur].is_empty() && guard <= analytics.papers.len() {
        guard += 1;
        let best_in = flow_in[cur]
            .iter()
            .copied()
            .map(|p| (p, n_minus[p] * n_plus[cur]))
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
        let Some((prev_v, spc)) = best_in else {
            break;
        };
        back_rev.push((cur, spc));
        cur = prev_v;
    }
    back_rev.push((cur, 0.0));
    back_rev.reverse();

    // Forward greedy max-SPC from seed_u to a sink
    let mut fwd: Vec<(usize, f64)> = vec![(seed_u, seed_spc)];
    let mut cur_f = seed_u;
    let mut guard_f = 0usize;
    while !flow_out[cur_f].is_empty() && guard_f <= analytics.papers.len() {
        guard_f += 1;
        let best_out = flow_out[cur_f]
            .iter()
            .copied()
            .map(|s| (s, n_minus[cur_f] * n_plus[s]))
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
        let Some((next_u, spc)) = best_out else {
            break;
        };
        fwd.push((next_u, spc));
        cur_f = next_u;
    }

    back_rev
        .into_iter()
        .chain(fwd)
        .enumerate()
        .map(|(step_idx, (node_idx, inc_spc))| {
            make_step(
                analytics,
                step_idx + 1,
                node_idx,
                n_minus,
                n_plus,
                inc_spc,
                norm_denom,
            )
        })
        .collect()
}

fn compute_rpys(
    analytics: &CorpusAnalytics,
    top_k: usize,
) -> (Vec<RpysYearPoint>, Vec<RpysYearPoint>) {
    // Aggregate incoming citations per cited publication year
    let mut year_cites: HashMap<i32, usize> = HashMap::new();
    let mut year_papers: HashMap<i32, usize> = HashMap::new();
    let mut year_top_paper: HashMap<i32, (usize, String, String)> = HashMap::new();

    for (idx, pm) in analytics.papers.iter().enumerate() {
        let yr = pm.record.year;
        if yr <= 0 {
            continue;
        }
        let c = analytics.in_adj[idx].len();
        *year_cites.entry(yr).or_insert(0) += c;
        if c > 0 {
            *year_papers.entry(yr).or_insert(0) += 1;
        }
        let replace = match year_top_paper.get(&yr) {
            None => true,
            Some((best_c, _, _)) => c > *best_c,
        };
        if replace {
            year_top_paper.insert(
                yr,
                (c, pm.record.id.clone(), pm.record.short_cite()),
            );
        }
    }

    let mut active_years: Vec<i32> = year_cites
        .iter()
        .filter(|(_, &c)| c > 0)
        .map(|(&y, _)| y)
        .collect();
    if active_years.is_empty() {
        return (Vec::new(), Vec::new());
    }
    active_years.sort_unstable();

    let min_yr = active_years[0];
    let max_yr = active_years[active_years.len() - 1];
    let mut series = Vec::with_capacity((max_yr - min_yr + 1).max(1) as usize);

    for yr in min_yr..=max_yr {
        let cites = year_cites.get(&yr).copied().unwrap_or(0);
        let cited_p = year_papers.get(&yr).copied().unwrap_or(0);
        let mut win_vals = [0.0_f64; 5];
        for (slot, offset) in (-2..=2).enumerate() {
            win_vals[slot] = year_cites.get(&(yr + offset)).copied().unwrap_or(0) as f64;
        }
        win_vals.sort_by(|a, b| a.total_cmp(b));
        let median_5yr = win_vals[2];
        let deviation_5yr = (cites as f64) - median_5yr;

        let (top_id, top_cite) = year_top_paper
            .get(&yr)
            .map(|(_, id, cite)| (id.clone(), cite.clone()))
            .unwrap_or_default();

        if cites > 0 || deviation_5yr.abs() > 1e-6 {
            series.push(RpysYearPoint {
                year: yr,
                citations_received: cites,
                cited_papers: cited_p,
                median_5yr,
                deviation_5yr,
                top_cited_paper_id: top_id,
                top_cited_paper_cite: top_cite,
            });
        }
    }

    let mut peaks: Vec<RpysYearPoint> = series
        .iter()
        .filter(|p| p.citations_received > 0 && p.deviation_5yr > 0.0)
        .cloned()
        .collect();
    peaks.sort_by(|a, b| {
        b.deviation_5yr
            .total_cmp(&a.deviation_5yr)
            .then_with(|| b.citations_received.cmp(&a.citations_received))
            .then_with(|| a.year.cmp(&b.year))
    });
    peaks.truncate(top_k);

    (series, peaks)
}

fn compute_sparse_pair_similarity(
    analytics: &CorpusAnalytics,
    feature_adj: &[Vec<usize>],
    inverted_adj: &[Vec<usize>],
    top_k: usize,
) -> Vec<PaperPairSimilarity> {
    let mut pair_shared: HashMap<(usize, usize), usize> = HashMap::new();
    const MAX_HUB_FANOUT: usize = 512;

    for sharing_list in inverted_adj {
        if sharing_list.len() < 2 || sharing_list.len() > MAX_HUB_FANOUT {
            continue;
        }
        for pos_a in 0..sharing_list.len() {
            let a = sharing_list[pos_a];
            for &b in &sharing_list[(pos_a + 1)..] {
                if a == b {
                    continue;
                }
                let key = if a < b { (a, b) } else { (b, a) };
                *pair_shared.entry(key).or_insert(0) += 1;
            }
        }
    }

    let mut pairs: Vec<PaperPairSimilarity> = pair_shared
        .into_iter()
        .filter_map(|((a, b), shared)| {
            let deg_a = feature_adj[a].len();
            let deg_b = feature_adj[b].len();
            if deg_a == 0 || deg_b == 0 || shared == 0 {
                return None;
            }
            let salton_cosine = (shared as f64) / ((deg_a as f64) * (deg_b as f64)).sqrt();
            let union = (deg_a + deg_b).saturating_sub(shared).max(1);
            let jaccard = (shared as f64) / (union as f64);
            let pa = &analytics.papers[a].record;
            let pb = &analytics.papers[b].record;
            Some(PaperPairSimilarity {
                paper_a_id: pa.id.clone(),
                paper_a_cite: pa.short_cite(),
                paper_a_disc: pa.disc.code().to_string(),
                paper_b_id: pb.id.clone(),
                paper_b_cite: pb.short_cite(),
                paper_b_disc: pb.disc.code().to_string(),
                shared_count: shared,
                deg_a,
                deg_b,
                salton_cosine,
                jaccard,
                cross_discipline: pa.disc != pb.disc,
            })
        })
        .collect();

    pairs.sort_by(|x, y| {
        y.salton_cosine
            .total_cmp(&x.salton_cosine)
            .then_with(|| y.shared_count.cmp(&x.shared_count))
            .then_with(|| x.paper_a_id.cmp(&y.paper_a_id))
            .then_with(|| x.paper_b_id.cmp(&y.paper_b_id))
    });
    pairs.truncate(top_k);
    pairs
}

pub fn format_backbone_csv(report: &BackboneAnalysisReport) -> String {
    let mut lines = Vec::new();
    lines.push(
        "section,rank_or_step,left_id,left_label,right_id,right_label,primary_metric,secondary_metric,auxiliary_int,cross_discipline"
            .to_string(),
    );

    for step in &report.global_main_path {
        lines.push(format!(
            "global_main_path,{},{},{},,,{:.6},{:.2},{},false",
            step.step,
            csv_escape(&step.paper_id),
            csv_escape(&format!("{} ({}) {}", step.short_cite, step.year, step.discipline)),
            step.incoming_spc_norm,
            step.incoming_spc,
            step.year,
        ));
    }
    for step in &report.key_route_main_path {
        lines.push(format!(
            "key_route_path,{},{},{},,,{:.6},{:.2},{},false",
            step.step,
            csv_escape(&step.paper_id),
            csv_escape(&format!("{} ({}) {}", step.short_cite, step.year, step.discipline)),
            step.incoming_spc_norm,
            step.incoming_spc,
            step.year,
        ));
    }
    for (idx, edge) in report.top_spc_edges.iter().enumerate() {
        lines.push(format!(
            "top_spc_edge,{},{},{},{},{},{:.6},{:.2},{},{}",
            idx + 1,
            csv_escape(&edge.from_id),
            csv_escape(&format!("{} ({})", edge.from_cite, edge.from_year)),
            csv_escape(&edge.to_id),
            csv_escape(&format!("{} ({})", edge.to_cite, edge.to_year)),
            edge.spc_norm,
            edge.spc,
            edge.to_year - edge.from_year,
            edge.cross_discipline,
        ));
    }
    for (idx, rpys) in report.rpys_landmark_peaks.iter().enumerate() {
        lines.push(format!(
            "rpys_peak,{},{},{},,,{:.3},{:.3},{},false",
            idx + 1,
            rpys.year,
            csv_escape(&rpys.top_cited_paper_cite),
            rpys.deviation_5yr,
            rpys.median_5yr,
            rpys.citations_received,
        ));
    }
    for (idx, pair) in report.top_bibliographic_coupling.iter().enumerate() {
        lines.push(format!(
            "bib_coupling,{},{},{},{},{},{:.6},{:.6},{},{}",
            idx + 1,
            csv_escape(&pair.paper_a_id),
            csv_escape(&pair.paper_a_cite),
            csv_escape(&pair.paper_b_id),
            csv_escape(&pair.paper_b_cite),
            pair.salton_cosine,
            pair.jaccard,
            pair.shared_count,
            pair.cross_discipline,
        ));
    }
    for (idx, pair) in report.top_co_citation.iter().enumerate() {
        lines.push(format!(
            "co_citation,{},{},{},{},{},{:.6},{:.6},{},{}",
            idx + 1,
            csv_escape(&pair.paper_a_id),
            csv_escape(&pair.paper_a_cite),
            csv_escape(&pair.paper_b_id),
            csv_escape(&pair.paper_b_cite),
            pair.salton_cosine,
            pair.jaccard,
            pair.shared_count,
            pair.cross_discipline,
        ));
    }

    lines.join("\n") + "\n"
}

pub fn export_backbone_json(report: &BackboneAnalysisReport, path: &Path) -> Result<(), String> {
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| format!("Backbone JSON serialize error: {}", e))?;
    fs::write(path, json).map_err(|e| format!("Failed writing backbone JSON {:?}: {}", path, e))
}

pub fn export_backbone_csv(report: &BackboneAnalysisReport, path: &Path) -> Result<(), String> {
    let csv = format_backbone_csv(report);
    fs::write(path, csv).map_err(|e| format!("Failed writing backbone CSV {:?}: {}", path, e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytics::compute_corpus_analytics;
    use crate::corpus::build_empirical_corpus;
    use crate::models::{
        AnalyticsParams, CitationEdge, Discipline, OaStatus, PaperRecord, RetractionRecord,
    };

    fn mk_paper(id: &str, year: i32, disc: Discipline) -> PaperRecord {
        PaperRecord {
            id: id.to_string(),
            title: format!("Paper {}", id),
            authors: "Test Author".to_string(),
            year,
            venue: "Test Journal".to_string(),
            disc,
            doi: String::new(),
            arxiv_id: String::new(),
            openalex_id: String::new(),
            s2_id: String::new(),
            pmcid: String::new(),
            source_url: String::new(),
            oa_pdf_url: String::new(),
            oa_status: OaStatus::Gold,
            external_citations: None,
            abstract_text: String::new(),
            terms: Vec::new(),
            concepts: vec!["c_info_coding".to_string()],
            local_pdf_path: None,
            pdf_sha256: None,
            pdf_bytes: None,
            raw_references: Vec::new(),
            retraction: RetractionRecord::default(),
            datacite_links: Vec::new(),
            bio_entities: Vec::new(),
        }
    }

    fn mk_edge(citer: &str, cited: &str) -> CitationEdge {
        CitationEdge {
            source: citer.to_string(),
            target: cited.to_string(),
            provenance: "test".to_string(),
        }
    }

    #[test]
    fn batagelj_spc_exact_counts_and_main_path_on_diamond_dag() {
        // Knowledge flow: s(2000) -> a(2002), s -> b(2002), a -> m(2005), b -> m(2005),
        // m -> t1(2008), m -> t2(2009), s -> direct_sink(2010)
        // Total s -> sinks paths = 2*2 + 1 = 5.
        // Edge a->m has N^-(a)=1, N^+(m)=2 => SPC = 2.
        // Edge s->a has N^-(s)=1, N^+(a)=2 => SPC = 2.
        // Edge s->direct_sink has SPC = 1*1 = 1.
        let papers = vec![
            mk_paper("s", 2000, Discipline::INF),
            mk_paper("a", 2002, Discipline::NET),
            mk_paper("b", 2002, Discipline::NET),
            mk_paper("m", 2005, Discipline::ML),
            mk_paper("t1", 2008, Discipline::EVO),
            mk_paper("t2", 2009, Discipline::EVO),
            mk_paper("direct_sink", 2010, Discipline::SCI),
        ];
        let edges = vec![
            mk_edge("a", "s"),
            mk_edge("b", "s"),
            mk_edge("m", "a"),
            mk_edge("m", "b"),
            mk_edge("t1", "m"),
            mk_edge("t2", "m"),
            mk_edge("direct_sink", "s"),
        ];
        let analytics = compute_corpus_analytics(&papers, &edges, &AnalyticsParams::default());
        let report = compute_knowledge_backbone(&analytics, 10);

        assert_eq!(report.source_count, 1);
        assert_eq!(report.sink_count, 3);
        assert_eq!(report.cycles_broken, 0);
        assert!((report.total_source_to_sink_paths - 5.0).abs() < 1e-12);
        // Top SPC edges must have SPC = 2.0 (normalized 0.4)
        assert!((report.top_spc_edges[0].spc - 2.0).abs() < 1e-12);
        assert!((report.top_spc_edges[0].spc_norm - 0.4).abs() < 1e-12);

        // Global main path must traverse s -> (a or b) -> m -> (t1 or t2), length 4
        assert_eq!(report.global_main_path.len(), 4);
        assert_eq!(report.global_main_path[0].paper_id, "s");
        assert_eq!(report.global_main_path[2].paper_id, "m");
        assert_eq!(report.key_route_main_path.len(), 4);
        assert_eq!(report.key_route_main_path[0].paper_id, "s");
    }

    #[test]
    fn rpys_and_coupling_cocitation_salton_cosine_exact() {
        // r1(1948), r2(1955), p1(2000) cites r1,r2; p2(2001) cites r1,r2,r3(1960);
        // c1(2010), c2(2011) both cite p1 and p2.
        let papers = vec![
            mk_paper("r1", 1948, Discipline::INF),
            mk_paper("r2", 1955, Discipline::INF),
            mk_paper("r3", 1960, Discipline::NET),
            mk_paper("p1", 2000, Discipline::ML),
            mk_paper("p2", 2001, Discipline::EVO),
            mk_paper("c1", 2010, Discipline::SCI),
            mk_paper("c2", 2011, Discipline::SCI),
        ];
        let edges = vec![
            mk_edge("p1", "r1"),
            mk_edge("p1", "r2"),
            mk_edge("p2", "r1"),
            mk_edge("p2", "r2"),
            mk_edge("p2", "r3"),
            mk_edge("c1", "p1"),
            mk_edge("c1", "p2"),
            mk_edge("c2", "p1"),
            mk_edge("c2", "p2"),
        ];
        let analytics = compute_corpus_analytics(&papers, &edges, &AnalyticsParams::default());
        let report = compute_knowledge_backbone(&analytics, 10);

        // Bibliographic coupling between p1 (deg 2) and p2 (deg 3): shared = 2, Salton = 2/sqrt(6), Jaccard = 2/3
        let bc = report
            .top_bibliographic_coupling
            .iter()
            .find(|p| {
                (p.paper_a_id == "p1" && p.paper_b_id == "p2")
                    || (p.paper_a_id == "p2" && p.paper_b_id == "p1")
            })
            .expect("p1-p2 coupling present");
        assert_eq!(bc.shared_count, 2);
        assert!((bc.salton_cosine - (2.0 / 6.0_f64.sqrt())).abs() < 1e-12);
        assert!((bc.jaccard - (2.0 / 3.0)).abs() < 1e-12);

        // Co-citation between p1 and p2: shared citers c1, c2 => Salton = 1.0, Jaccard = 1.0
        let cc = report
            .top_co_citation
            .iter()
            .find(|p| {
                (p.paper_a_id == "p1" && p.paper_b_id == "p2")
                    || (p.paper_a_id == "p2" && p.paper_b_id == "p1")
            })
            .expect("p1-p2 co-citation present");
        assert_eq!(cc.shared_count, 2);
        assert!((cc.salton_cosine - 1.0).abs() < 1e-12);
        assert!((cc.jaccard - 1.0).abs() < 1e-12);

        // RPYS: 1948 has 2 citations and surrounding [1946,1947,1948,1949,1950] has median 0 => deviation 2.0
        let peak_1948 = report
            .rpys_landmark_peaks
            .iter()
            .find(|y| y.year == 1948)
            .expect("1948 RPYS peak");
        assert_eq!(peak_1948.citations_received, 2);
        assert!((peak_1948.deviation_5yr - 2.0).abs() < 1e-12);
    }

    #[test]
    fn empirical_corpus_backbone_and_json_csv_roundtrip() {
        let (papers, edges) = build_empirical_corpus();
        let analytics = compute_corpus_analytics(&papers, &edges, &AnalyticsParams::default());
        let report = compute_knowledge_backbone(&analytics, 10);

        assert_eq!(report.total_papers, 47);
        assert!(report.total_source_to_sink_paths >= 10.0);
        assert!(report.global_main_path.len() >= 3);
        assert!(!report.key_route_main_path.is_empty());
        assert!(!report.rpys_landmark_peaks.is_empty());
        assert!(!report.top_bibliographic_coupling.is_empty());
        assert!(!report.top_co_citation.is_empty());

        let tmp_dir = std::env::temp_dir().join("cit_atlas_backbone_test");
        let _ = fs::create_dir_all(&tmp_dir);
        let json_p = tmp_dir.join("backbone.json");
        let csv_p = tmp_dir.join("backbone.csv");
        export_backbone_json(&report, &json_p).expect("write json");
        export_backbone_csv(&report, &csv_p).expect("write csv");

        let parsed: BackboneAnalysisReport =
            serde_json::from_str(&fs::read_to_string(&json_p).expect("read json"))
                .expect("parse json");
        assert_eq!(parsed.total_papers, report.total_papers);
        assert_eq!(parsed.global_main_path.len(), report.global_main_path.len());

        let csv_text = fs::read_to_string(&csv_p).expect("read csv");
        assert!(csv_text.contains("global_main_path"));
        assert!(csv_text.contains("rpys_peak"));
        assert!(csv_text.contains("bib_coupling"));
        assert!(csv_text.contains("co_citation"));
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
