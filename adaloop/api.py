"""Public entry points. Notebooks and scripts import only this module."""
from adaloop.analysis.b_grid import load_b_grid
from adaloop.analysis.datasets import dataset_table
from adaloop.analysis.loop_cost import load_loop_latency, summarize_loop_flops
from adaloop.analysis.loops_by_task import (
    loop_examples,
    loop_transition_table,
    plot_loops_by_task,
    task_accuracy_by_r,
)
from adaloop.analysis.pruning_inspection import inspect_pruning_selectors, plot_pruning_selection
from adaloop.core.controller.baselines import hull_mix, upper_hull
from adaloop.core.controller.chooser import Chooser, chooser_loss
from adaloop.core.controller.curves import interpolation_weights
from adaloop.core.controller.diagnostics import path_stats
from adaloop.core.controller.features import pass_features, top_features
from adaloop.core.controller.fit_split import carve_val
from adaloop.core.controller.heuristic import heuristic_actions
from adaloop.core.controller.inputs import fit_normalizer, node_scalars, policy_inputs, tree_data
from adaloop.core.controller.objectives import (
    backward_values,
    expected_reward_loss,
    leaf_rewards,
    reach_probabilities,
    supervised_loss,
    supervised_targets,
)
from adaloop.core.controller.policy import Policy
from adaloop.core.controller.pool import EXTRA_DEV, check_graded, item_weights, pooled
from adaloop.core.controller.rows import leaf_costs, policy_rows, select_on_dev
from adaloop.core.controller.synthetic import SYNTHETIC_PARAMS, synthetic_grid, synthetic_upfront
from adaloop.core.controller.tree import ACTIONS, action_mask, item_tree, path_name, walk
from adaloop.core.cost.flops import (
    REF_R,
    cost_params,
    cost_ref,
    flops_decode,
    flops_features,
    flops_partial,
    flops_prefill,
    flops_readout,
    flops_total,
    flops_vit,
    kv_cache_bytes,
    row_flops,
)
from adaloop.core.cost.meta import cost_params_from_config
from adaloop.core.eval.bootstrap import holm_adjust, paired_bootstrap_ci, paired_bootstrap_p
from adaloop.core.eval.extra_scorers import grade
from adaloop.core.eval.extract import extract_answer
from adaloop.core.eval.pareto import pareto_front
from adaloop.core.eval.regrade import add_correct_clean
from adaloop.core.eval.scorers import score, score_gqa, score_gqa_lmms, score_lmms, score_textvqa
from adaloop.core.eval.summary import summarize_rows
from adaloop.core.inspect.head_hooks import head_attention_stats, record_pass_internals
from adaloop.core.inspect.hooks import record_loop_layers, shared_layers
from adaloop.core.inspect.samples import (
    image_grids,
    loop_samples,
    missing_plots,
    pick_sample,
    split_by_image,
)
from adaloop.core.inspect.tables import (
    answers_table,
    item_answers,
    loop_task_table,
    pass_cosines,
    readout_table,
    summary_table,
    vector_table,
)
from adaloop.core.plots.inspect_overlays import plot_attention, plot_item_images, plot_patch_change
from adaloop.core.plots.inspect_states import (
    plot_layers,
    plot_pass_geometry,
    plot_pass_vectors,
    plot_readout,
    plot_top_tokens,
)
from adaloop.core.plots.inspect_summary import plot_inspect_summary, plot_task_signals
from adaloop.core.model.budget import generate_answers
from adaloop.core.model.hooks import record_attention_mass, record_first_logits, record_pass_states
from adaloop.core.model.inference import generate, generate_batch, last_logits
from adaloop.core.model.kv_measure import measure_kv_bytes
from adaloop.core.model.load import load_model, load_models, unload_model
from adaloop.core.model.loops import count_layer_calls, expected_layer_calls, set_loops
from adaloop.core.model.stage_hooks import count_hooks, record_stages
from adaloop.core.model.prompting import prepare_inputs
from adaloop.core.plots.accuracy_vs_r import plot_accuracy_vs_r
from adaloop.core.plots.colors import METHOD_COLORS, VARIANT_LINESTYLES
from adaloop.core.plots.compression import plot_pareto
from adaloop.core.plots.cost_model import plot_cost_model
from adaloop.core.plots.grid_surface import plot_cell_pareto, plot_kr_accuracy
from adaloop.core.plots.headroom import plot_headroom
from adaloop.core.plots.iso_cost import plot_iso_cost
from adaloop.core.plots.pass_state import plot_pass_state
from adaloop.core.plots.resolution import plot_resolution
from adaloop.core.plots.save import save_figure, save_table
from adaloop.core.plots.stop_gate import plot_stop_gate
from adaloop.core.plots.style import set_paper_style
from adaloop.core.plots.thinking_off import plot_thinking_off
from adaloop.core.plots.token_scan import plot_token_scan
from adaloop.core.tokens.prune import extract_visual_tokens, prune_inputs
from adaloop.core.tokens.selectors import (
    n_keep_for,
    question_embeddings,
    random_selector,
    text_mean_selector,
    uniform_selector,
)
from adaloop.core.train.lora import (
    attach_lora,
    expected_target_count,
    load_lora,
    lora_parameters,
    lora_target_names,
    remove_lora,
)
from adaloop.core.train.schedule import pairing_table, teacher_depth, variant_config, variant_name
from adaloop.core.train.teacher import answer_log_probs, split_top
from adaloop.core.train.teacher_store import load_records, read_index
from adaloop.data.extra import build_extra_splits, load_extra
from adaloop.data.extra_train import build_extra_train_splits, load_extra_train
from adaloop.orchestration.cross_gpu import compare_gpu_runs, cross_gpu_items
from adaloop.orchestration.extra_grid import (
    extra_dir,
    extra_rerun_items,
    run_folder,
    saved_extra_grid_complete,
    saved_grid_complete,
)
from adaloop.data.gqa import build_gqa_splits, load_gqa
from adaloop.data.post.eval_hashes import all_eval_hashes
from adaloop.data.post.images import dhash, near_eval, phash
from adaloop.data.post.store import load_post_data, post_store_hashes
from adaloop.data.splits import load_manifest, make_splits
from adaloop.data.textvqa import build_textvqa_splits, load_textvqa
from adaloop.orchestration.analysis import batch_regime_table, cell_table, headroom_table, load_grid, noise_rate
from adaloop.orchestration.audit import wrong_predictions
from adaloop.orchestration.baselines import (
    early_exit_rows,
    main_only_rows,
    no_h_rows,
    random_rows,
    save_baseline_rows,
    tokens_only_rows,
    upfront_15way_rows,
)
from adaloop.orchestration.compare import (
    comparison_cells,
    comparison_table,
    latency_table,
    pick_winner,
    run_comparison,
)
from adaloop.orchestration.batch_diagnostic import diagnose_batch
from adaloop.orchestration.batching import batchable_items, item_chunks
from adaloop.orchestration.cell_policies import (
    best_fixed_cell_rows,
    best_fixed_rows,
    cell_arrays,
    grid_cells,
    oracle_rows,
)
from adaloop.orchestration.cells import check_batched
from adaloop.orchestration.compress import METHODS, compress, encode_vision
from adaloop.orchestration.capacity import chosen_arch, run_capacity
from adaloop.orchestration.controller import greedy_exits, run_controller, run_heuristic, train_policy
from adaloop.orchestration.diagnostics import collapse_table
from adaloop.orchestration.copies import compare_copies, time_copies
from adaloop.orchestration.cost_timing import (
    cost_grid,
    estimate_grid_hours,
    time_grid,
    time_prefill,
    time_throughput,
)
from adaloop.orchestration.evaluate import (
    evaluate_item,
    read_answer,
    read_results,
    run_evaluation,
)
from adaloop.orchestration.features import load_features, run_item_cells, run_items_cells, save_features
from adaloop.orchestration.full_run import (
    estimate_full_run,
    full_result_path,
    full_run_config,
    run_full,
    shard_items,
    summarize_full,
)
from adaloop.orchestration.results import result_path
from adaloop.orchestration.grid import (
    cell_subset,
    count_done,
    grid_config,
    grid_dir,
    grid_items,
    grid_remaining,
    merge_grid,
    rerun_items,
    noise_items,
    run_grid,
)
from adaloop.orchestration.headline import (
    by_cap_table,
    comparison_vs_controller,
    headline_table,
    iso_cost_points,
    report_split,
    run_headline,
    split_label,
)
from adaloop.orchestration.headroom_gate import headroom_by_lambda, headroom_gate
from adaloop.orchestration.inputs import item_inputs, item_prompt
from adaloop.orchestration.item_images import build_item_images, load_item_images
from adaloop.orchestration.judge import judge_folder, load_judge, merge_judge, validate_judge
from adaloop.orchestration.lora_checks import (
    lora_eval_probe,
    lora_grad_norms,
    one_step_check,
    probe_loss,
    student_layer_calls,
)
from adaloop.orchestration.lora_data import load_targets, schedule_table, student_inputs, item_loss
from adaloop.orchestration.pareto import (
    pareto_cells,
    pareto_seconds_per_answer,
    pareto_status,
    pareto_table,
    run_pareto,
)
from adaloop.data.agentic import load_androidcontrol, load_vstar
from adaloop.data.multiimage import load_multiimage
from adaloop.data.multiturn import build_multiturn, load_multiturn
from adaloop.orchestration.agentic import agentic_hash, agentic_table, n_answers, run_agentic
from adaloop.orchestration.agentic_calls import android_calls, vstar_calls
from adaloop.orchestration.multiimage import multiimage_table, run_multiimage
from adaloop.orchestration.multiturn import multiturn_kv_check, run_multiturn
from adaloop.orchestration.multiturn_report import load_turns, multiturn_report
from adaloop.orchestration.loop_inspect import (
    capture_item,
    capture_passes,
    load_loop_inspect,
    load_record_items,
    loop_items,
    run_loop_inspect,
    sample_images,
)
from adaloop.orchestration.loop_tasks import run_loop_summary, run_loop_tasks
from adaloop.orchestration.grounding_analysis import load_grounding_tables, run_grounding_analysis
from adaloop.orchestration.grounding_cases import load_grounding_cases
from adaloop.orchestration.loop_grounding import capture_grounding, run_loop_grounding
from adaloop.orchestration.pass_state import check_pass_state
from adaloop.orchestration.policies import extra_dev_table, run_policies
from adaloop.orchestration.pool import load_pool, load_pool_upfront, pool_folders
from adaloop.orchestration.post_data import build_post_data, post_data_dir, post_data_eval_hashes
from adaloop.orchestration.preview import load_preview, save_preview
from adaloop.orchestration.probe import probe_items, probe_report, probe_rerun_items
from adaloop.orchestration.profile import profile_cells, profile_item, profile_items, profile_table
from adaloop.orchestration.resolution import (
    resolution_cells,
    resolution_gain,
    resolution_memory,
    resolution_table,
    resolution_token_counts,
    run_resolution,
)
from adaloop.orchestration.run_check import check_run
from adaloop.orchestration.run_meta import record_launch
from adaloop.orchestration.noise_check import first_run_rows, noise_report, noise_sets, run_noise_check
from adaloop.orchestration.gate_train import (
    capture_cells,
    gate_train_sets,
    run_gate_train,
    single_image_config,
    single_image_items,
)
from adaloop.core.model.gold_nll import gold_targets, target_ids, teacher_forced_logp
from adaloop.orchestration.stage_b import (
    capture_stage_b_item,
    check_stage_b_items,
    load_stage_b_item,
    run_stage_b,
    stage_b_items,
)
from adaloop.orchestration.keypatch import (
    keypatch_item,
    keypatch_item_list,
    keypatch_items,
    keypatch_report,
    run_keypatch,
)
from adaloop.orchestration.synthetic_run import write_synthetic_grid
from adaloop.orchestration.teacher_cache import (
    build_teacher_cache,
    check_teacher_live,
    teacher_dir,
    teacher_items,
    teacher_records,
    teacher_run_config,
    teacher_summary,
    teacher_total_records,
)
from adaloop.orchestration.stop_gate import load_stop_gate, run_stop_gate
from adaloop.orchestration.sets import (
    check_judge_verifiers,
    check_set_verifiers,
    read_set,
    save_set,
    set_ids,
    set_items,
    set_rows,
)
from adaloop.orchestration.set_loops import loop_score_table, run_set_loops, save_set_loop_rows
from adaloop.orchestration.set_compare import load_set_compare, run_set_compare, set_compare_cells
from adaloop.orchestration.token_scan import run_token_scan, token_scan_table
from adaloop.orchestration.torch_trace import trace_item
from adaloop.orchestration.train_lora import lora_run_dir, lora_run_estimate, require_compressor, train_lora
from adaloop.orchestration.tree import (
    build_tree,
    check_test_allowed,
    controller_dir,
    controller_settings,
    load_controller_inputs,
    run_tree,
)
from adaloop.orchestration.upfront import load_upfront, run_upfront, upfront_dir, upfront_features
from adaloop.schemas.cost import CostParams
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import GenerationResult, LoadedVLM
from utils.env import setup_notebook
from utils.gpus import select_gpu_group
from utils.hashing import config_hash, git_hash
from utils.images import load_image, resize_long_side
from utils.io import load_config
from utils.paths import latest_saved, require_saved
from utils.servers import is_gpu_host, server_name

from adaloop.core.cost.flops import flops_multi_image
from adaloop.core.model.conversation import prepare_multi_image
from adaloop.core.tokens.methods.crisp_lite import noun_relevance, question_nouns, word_embeddings
from adaloop.orchestration.compress import lowres_res_px
from adaloop.orchestration.keypatch import attention_map
from adaloop.orchestration.multiimage import image_slots, multiimage_inputs
from adaloop.data.capabilities import capability_table
from adaloop.analysis.controller import controller_tables
from adaloop.core.plots.controller_paper import plot_controller_policies, plot_controller_signals
from adaloop.analysis.evidence import evidence_examples, evidence_tables
from adaloop.core.plots.evidence import plot_evidence_accuracy, plot_evidence_overlay, plot_recall_accuracy
from adaloop.orchestration.evidence import run_evidence
from adaloop.core.tokens.evidence_select import evidence_recall, gold_box_select
from adaloop.orchestration.latency_pass import run_latency_pass
from adaloop.analysis.compression import compression_table, capability_sensitivity, matched_cost_summary, interpretation_note
from adaloop.analysis.loop_depth import accuracy_by_r, loop_gain_table, transition_table, best_r_comparison, transition_to_best
from adaloop.analysis.paper_rows import load_paper_rows
from adaloop.analysis.retention import retention_table
from adaloop.analysis.stats import accuracy_table, paired_reference_table, rerun_noise
from adaloop.analysis.stats import paper_headline_table
from adaloop.core.plots.accuracy_vs_r import plot_accuracy_by_capability
from adaloop.core.plots.compression import plot_compression_table
from adaloop.core.plots.grid_surface import plot_kr_heatmaps
from adaloop.core.plots.pareto_paper import plot_pareto_panels, plot_retention_scatter
from adaloop.core.plots.transitions import plot_transitions, plot_headroom_paper
from adaloop.analysis.kr_grid import kr_accuracy, recovery_table, best_r_by_k, equal_compute_table, oracle_headroom, allocation_headroom_table
__all__ = [
    "load_b_grid",
    "dataset_table",
    "task_accuracy_by_r",
    "loop_transition_table",
    "loop_examples",
    "plot_loops_by_task",
    "summarize_loop_flops",
    "load_loop_latency",
    "run_stop_gate",
    "load_stop_gate",
    "check_set_verifiers",
    "check_judge_verifiers",
    "read_set",
    "save_set",
    "set_ids",
    "set_items",
    "set_rows",
    "loop_score_table",
    "run_set_loops",
    "save_set_loop_rows",
    "load_set_compare",
    "run_set_compare",
    "set_compare_cells",
    "plot_stop_gate",
    "answers_table",
    "image_grids",
    "item_answers",
    "loop_samples",
    "loop_task_table",
    "pick_sample",
    "missing_plots",
    "sample_images",
    "split_by_image",
    "plot_item_images",
    "plot_task_signals",
    "plot_top_tokens",
    "load_record_items",
    "pass_cosines",
    "plot_attention",
    "plot_inspect_summary",
    "plot_layers",
    "plot_pass_geometry",
    "plot_pass_vectors",
    "plot_patch_change",
    "plot_readout",
    "readout_table",
    "summary_table",
    "vector_table",
    "capture_item",
    "capture_passes",
    "load_loop_inspect",
    "loop_items",
    "record_loop_layers",
    "run_loop_inspect",
    "run_loop_summary",
    "run_loop_tasks",
    "capture_grounding",
    "load_grounding_cases",
    "load_grounding_tables",
    "run_grounding_analysis",
    "run_loop_grounding",
    "shared_layers",
    "ACTIONS",
    "Chooser",
    "check_run",
    "chooser_loss",
    "interpolation_weights",
    "holm_adjust",
    "paired_bootstrap_p",
    "plot_iso_cost",
    "early_exit_rows",
    "no_h_rows",
    "random_rows",
    "record_launch",
    "capture_cells",
    "gate_train_sets",
    "run_gate_train",
    "first_run_rows",
    "noise_report",
    "noise_sets",
    "run_noise_check",
    "keypatch_item",
    "keypatch_item_list",
    "keypatch_items",
    "keypatch_report",
    "run_keypatch",
    "save_baseline_rows",
    "tokens_only_rows",
    "upfront_15way_rows",
    "best_fixed_cell_rows",
    "best_fixed_rows",
    "hull_mix",
    "upper_hull",
    "cell_arrays",
    "grid_cells",
    "oracle_rows",
    "by_cap_table",
    "comparison_vs_controller",
    "headline_table",
    "iso_cost_points",
    "report_split",
    "run_headline",
    "split_label",
    "headroom_gate",
    "headroom_by_lambda",
    "write_synthetic_grid",
    "load_upfront",
    "run_upfront",
    "upfront_dir",
    "upfront_features",
    "SYNTHETIC_PARAMS",
    "synthetic_grid",
    "synthetic_upfront",
    "Policy",
    "action_mask",
    "backward_values",
    "build_tree",
    "check_test_allowed",
    "controller_dir",
    "controller_settings",
    "latest_saved",
    "load_preview",
    "require_saved",
    "save_preview",
    "cost_params_from_config",
    "expected_reward_loss",
    "fit_normalizer",
    "greedy_exits",
    "heuristic_actions",
    "item_tree",
    "leaf_costs",
    "leaf_rewards",
    "load_controller_inputs",
    "node_scalars",
    "path_name",
    "policy_inputs",
    "policy_rows",
    "run_controller",
    "build_item_images",
    "carve_val",
    "load_item_images",
    "chosen_arch",
    "top_features",
    "reach_probabilities",
    "run_capacity",
    "collapse_table",
    "path_stats",
    "run_heuristic",
    "run_policies",
    "run_tree",
    "select_on_dev",
    "supervised_loss",
    "supervised_targets",
    "train_policy",
    "tree_data",
    "walk",
    "build_post_data",
    "dhash",
    "load_post_data",
    "post_store_hashes",
    "near_eval",
    "phash",
    "post_data_dir",
    "post_data_eval_hashes",
    "count_hooks",
    "plot_token_scan",
    "profile_cells",
    "profile_item",
    "profile_items",
    "profile_table",
    "record_stages",
    "run_token_scan",
    "token_scan_table",
    "trace_item",
    "attach_lora",
    "expected_target_count",
    "item_loss",
    "load_lora",
    "load_targets",
    "lora_eval_probe",
    "lora_grad_norms",
    "lora_parameters",
    "lora_run_dir",
    "lora_run_estimate",
    "lora_target_names",
    "one_step_check",
    "pairing_table",
    "pareto_cells",
    "pareto_front",
    "pareto_seconds_per_answer",
    "pareto_status",
    "pareto_table",
    "probe_loss",
    "REF_R",
    "answer_log_probs",
    "build_teacher_cache",
    "check_teacher_live",
    "CostParams",
    "GenerationResult",
    "Item",
    "LoadedVLM",
    "METHOD_COLORS",
    "METHODS",
    "remove_lora",
    "require_compressor",
    "schedule_table",
    "student_inputs",
    "student_layer_calls",
    "teacher_depth",
    "train_lora",
    "variant_config",
    "VARIANT_LINESTYLES",
    "build_gqa_splits",
    "build_textvqa_splits",
    "check_batched",
    "diagnose_batch",
    "batchable_items",
    "item_chunks",
    "check_pass_state",
    "compare_copies",
    "comparison_cells",
    "comparison_table",
    "compress",
    "config_hash",
    "cost_grid",
    "cost_params",
    "encode_vision",
    "cost_ref",
    "cell_table",
    "count_layer_calls",
    "estimate_full_run",
    "estimate_grid_hours",
    "evaluate_item",
    "expected_layer_calls",
    "extract_answer",
    "extract_visual_tokens",
    "flops_decode",
    "flops_features",
    "flops_partial",
    "flops_prefill",
    "flops_readout",
    "flops_total",
    "flops_vit",
    "full_result_path",
    "full_run_config",
    "generate",
    "generate_answers",
    "generate_batch",
    "git_hash",
    "batch_regime_table",
    "count_done",
    "grid_config",
    "grid_dir",
    "grid_items",
    "grid_remaining",
    "is_gpu_host",
    "server_name",
    "item_inputs",
    "item_prompt",
    "kv_cache_bytes",
    "last_logits",
    "latency_table",
    "load_config",
    "load_features",
    "load_gqa",
    "load_grid",
    "load_image",
    "load_manifest",
    "load_model",
    "load_models",
    "load_records",
    "load_textvqa",
    "make_splits",
    "headroom_table",
    "merge_grid",
    "noise_rate",
    "n_keep_for",
    "paired_bootstrap_ci",
    "pass_features",
    "pick_winner",
    "plot_accuracy_vs_r",
    "plot_cell_pareto",
    "plot_cost_model",
    "plot_headroom",
    "plot_kr_accuracy",
    "plot_pareto",
    "plot_pruning_selection",
    "plot_pass_state",
    "plot_resolution",
    "plot_thinking_off",
    "prepare_inputs",
    "prune_inputs",
    "inspect_pruning_selectors",
    "question_embeddings",
    "random_selector",
    "read_index",
    "read_answer",
    "read_results",
    "record_attention_mass",
    "record_first_logits",
    "record_pass_states",
    "rerun_items",
    "noise_items",
    "resize_long_side",
    "resolution_cells",
    "resolution_gain",
    "resolution_memory",
    "resolution_table",
    "resolution_token_counts",
    "row_flops",
    "result_path",
    "run_comparison",
    "run_evaluation",
    "run_full",
    "run_grid",
    "run_pareto",
    "run_item_cells",
    "run_resolution",
    "run_items_cells",
    "save_figure",
    "save_features",
    "save_table",
    "score",
    "score_gqa",
    "score_gqa_lmms",
    "score_lmms",
    "score_textvqa",
    "select_gpu_group",
    "set_loops",
    "set_paper_style",
    "setup_notebook",
    "shard_items",
    "split_top",
    "summarize_full",
    "summarize_rows",
    "teacher_dir",
    "teacher_items",
    "teacher_records",
    "teacher_run_config",
    "teacher_summary",
    "teacher_total_records",
    "text_mean_selector",
    "time_grid",
    "time_copies",
    "time_prefill",
    "time_throughput",
    "uniform_selector",
    "unload_model",
    "variant_name",
    "wrong_predictions",
    "all_eval_hashes",
    "build_extra_splits",
    "build_extra_train_splits",
    "load_extra_train",
    "extra_dir",
    "saved_extra_grid_complete",
    "saved_grid_complete",
    "extra_rerun_items",
    "run_folder",
    "cross_gpu_items",
    "compare_gpu_runs",
    "cell_subset",
    "load_extra",
    "probe_items",
    "probe_report",
    "probe_rerun_items",
    "build_multiturn",
    "load_multiimage",
    "load_androidcontrol",
    "load_vstar",
    "android_calls",
    "vstar_calls",
    "agentic_hash",
    "n_answers",
    "run_agentic",
    "agentic_table",
    "multiimage_table",
    "run_multiimage",
    "load_multiturn",
    "load_turns",
    "multiturn_kv_check",
    "multiturn_report",
    "run_multiturn",
    "measure_kv_bytes",
    "grade",
    "add_correct_clean",
    "judge_folder",
    "load_judge",
    "merge_judge",
    "validate_judge",
    "EXTRA_DEV",
    "check_graded",
    "item_weights",
    "pooled",
    "load_pool",
    "pool_folders",
    "load_pool_upfront",
    "main_only_rows",
    "extra_dev_table",
]

# nb14: stop-or-loop signals from the saved pass states
from adaloop.core.plots.loop_dims import plot_changing_dims, plot_right_wrong_diff, plot_state_values
from adaloop.core.plots.loop_passes import plot_pass_distributions, plot_pass_embedding
from adaloop.core.signals.patterns import PATTERNS, loop_pattern_labels, pattern_table, stop_rule_table
from adaloop.core.signals.probe import probe_table
from adaloop.core.signals.states import (
    difference_summary,
    pass_feature_table,
    pca_points,
    right_wrong_difference,
    state_dim_change,
    trajectory_items,
    umap_points,
)
from adaloop.orchestration.loop_signals import load_loop_signals

__all__ += [
    "PATTERNS",
    "difference_summary",
    "load_loop_signals",
    "loop_pattern_labels",
    "pass_feature_table",
    "pattern_table",
    "pca_points",
    "plot_changing_dims",
    "plot_pass_distributions",
    "plot_pass_embedding",
    "plot_right_wrong_diff",
    "plot_state_values",
    "probe_table",
    "right_wrong_difference",
    "state_dim_change",
    "stop_rule_table",
    "trajectory_items",
    "umap_points",
]

__all__ += [
    "capture_stage_b_item",
    "check_stage_b_items",
    "gold_targets",
    "head_attention_stats",
    "load_stage_b_item",
    "record_pass_internals",
    "run_stage_b",
    "single_image_config",
    "single_image_items",
    "stage_b_items",
    "target_ids",
    "teacher_forced_logp",
    "flops_multi_image",
    "prepare_multi_image",
    "noun_relevance",
    "question_nouns",
    "word_embeddings",
    "lowres_res_px",
    "attention_map",
    "image_slots",
    "multiimage_inputs",
    "capability_table",
    "controller_tables",
    "plot_controller_policies",
    "plot_controller_signals",
    "evidence_examples",
    "evidence_tables",
    "plot_evidence_accuracy",
    "plot_evidence_overlay",
    "plot_recall_accuracy",
    "run_evidence",
    "evidence_recall",
    "gold_box_select",
    "run_latency_pass",
    "compression_table",
    "capability_sensitivity",
    "matched_cost_summary",
    "interpretation_note",
    "accuracy_by_r",
    "loop_gain_table",
    "transition_table",
    "best_r_comparison",
    "transition_to_best",
    "load_paper_rows",
    "retention_table",
    "accuracy_table",
    "paired_reference_table",
    "rerun_noise",
    "paper_headline_table",
    "plot_accuracy_by_capability",
    "plot_compression_table",
    "plot_kr_heatmaps",
    "plot_pareto_panels",
    "plot_retention_scatter",
    "plot_transitions",
    "plot_headroom_paper",
    "kr_accuracy",
    "recovery_table",
    "best_r_by_k",
    "equal_compute_table",
    "oracle_headroom",
    "allocation_headroom_table",
]

# Variable-depth SFT (batch 064a, Dec 2)
from adaloop.core.train.depth_sft import depth_nll, depth_weights, gold_answer_ids, sample_backward  # noqa: E402
from adaloop.core.train.distill import training_mode  # noqa: E402
from adaloop.orchestration.depth_sft import (  # noqa: E402
    depth_eval_rows, depth_nll_probe, dev_items, grad_flow_check, readout_check, sft_items, train_depth_sft,
)
from adaloop.analysis.depth_sft import (  # noqa: E402
    depth_accuracy_table, depth_flops_table, depth_oracle_table, depth_training_table, depth_transition_table,
)

__all__ += [
    "depth_nll", "depth_weights", "gold_answer_ids", "sample_backward", "training_mode",
    "depth_eval_rows", "depth_nll_probe", "dev_items", "grad_flow_check", "readout_check", "sft_items",
    "train_depth_sft", "depth_accuracy_table", "depth_flops_table", "depth_oracle_table", "depth_training_table",
    "depth_transition_table",
]

# depth SFT v2 (grader-matched targets, validation, checkpoints) and the 2k mixture
from adaloop.core.eval.targets import best_target, item_score  # noqa: E402
from adaloop.core.train.depth_sft import lr_multiplier, training_steps  # noqa: E402
from adaloop.orchestration.depth_sft import (  # noqa: E402
    grad_accum_check, inspect_depth_items, pilot_validation_items, spread_items, textcheck_depth,
)
from adaloop.analysis.depth_sft import (  # noqa: E402
    checkpoint_table, plot_depth_curves, training_cost_table, training_curves, val_curves,
)
from adaloop.core.train.depth_sft import train_flops  # noqa: E402
from adaloop.data.sft_mix import build_mix, load_mix  # noqa: E402

__all__ += [
    "best_target", "item_score", "lr_multiplier", "training_steps", "grad_accum_check", "inspect_depth_items",
    "pilot_validation_items", "spread_items", "textcheck_depth", "checkpoint_table", "plot_depth_curves",
    "training_curves", "val_curves", "build_mix", "load_mix", "training_cost_table", "train_flops",
]

# upfront compute router (k, R before decoding; CPU)
from adaloop.analysis.router import plot_router_curves  # noqa: E402

__all__ += ["plot_router_curves"]

# learned early-exit gate at layer 17 (simulated early exit; CPU analysis)
from adaloop.analysis.halting import (  # noqa: E402
    halting_comparison, halting_policy_table, plot_halt_history, plot_halt_policies,
)

__all__ += ["halting_comparison", "halting_policy_table", "plot_halt_history", "plot_halt_policies"]
