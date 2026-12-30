/** Shapes of the committed result files in public/data/. */
export type Task = "reverse" | "arith";
export const TASKS: readonly Task[] = ["reverse", "arith"];

export interface StrategyRow {
  name: string;
  acc: Record<Task, number>;
  loss: Record<Task, number>;
  retained: Record<Task, number>;
  delta?: Record<Task, number>;
  conflicts: number;
  semantic?: number;
  balance?: number;
}

export interface OracleBlock {
  points: { strategy: string; predicted: number; actual: number }[];
  choice: { predicted: number; actual: number; acc: Record<Task, number> };
  confirmation: { fell_back_to_reference: boolean };
  best_uniform: { name: string; actual: number };
  gap_vs_best_uniform: number;
  within_2pct: boolean;
  spearman: number;
  runtime_s: number;
  acceptance_met: boolean;
  flag_on: boolean;
}

export interface SemanticBlock {
  profile_batches: number;
  spearman_crosstalk_vs_damage: number;
  spearman_omega_vs_damage: number;
  flagged: string[];
  flagged_damage_share: number;
  share_threshold: number;
  points: { layer: string; task: Task; predicted: number; damage: number }[];
  balance: { chosen: number; on: string; trials: { balance: number; worst_retention: number }[] };
}

export interface Spread {
  min: number;
  max: number;
  mean: number;
}

export interface Seeds {
  seeds: number[];
  summary: {
    spearman_crosstalk_vs_damage: Spread;
    spearman_omega_vs_damage: Spread;
    flagged_damage_share: Spread;
    single_acc: Record<Task, Spread>;
    regmean_beats_leased_worst_task: number;
  };
}

export interface Experiment {
  command: string;
  quick: boolean;
  seeds: { base: number };
  config: { eval_batches: number; eval_batch_size: number; conflict_threshold: number };
  platform: { torch: string; python: string };
  timing_s: { total: number };
  single: Record<Task, Record<Task, { acc: number; loss: number }>>;
  strategies: StrategyRow[];
  leases?: {
    order: string[];
    ranks: Record<string, number>;
    max_cross_gram: number;
    max_merged_omega: number;
    single: Record<Task, number>;
    retained: Record<Task, number>;
    target_retention: number;
    target_met: boolean;
  };
  oracle?: OracleBlock;
  semantic?: SemanticBlock;
  forecast?: { probe_batches: number; spearman_vs_measured_omega: number; top_layer: string };
}

export interface LayerRow {
  layer: string;
  omega: number;
  omega_out: number;
  omega_in: number;
  iota: number;
  vec_cos: number;
  cos_out: number[];
  cos_in: number[];
  status: string;
  strategy: string;
  energy_lost: number;
  forecast_omega: number;
  crosstalk_on_reverse?: number;
  crosstalk_on_arith?: number;
  damage_reverse?: number;
  damage_arith?: number;
  semantic?: boolean;
  norm_reverse: number;
  norm_arith: number;
}

export interface Conflicts {
  threshold: number;
  pair: [string, string];
  layers: LayerRow[];
}

export async function loadJson<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return (await res.json()) as T;
}
