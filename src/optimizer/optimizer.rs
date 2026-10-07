//! HyperOptX - Main hyperparameter optimizer

use crate::error::Result;
use super::{
    config::{OptimizationConfig, OptimizeDirection},
    search_space::{SearchSpace, TrialParams},
    samplers::{Sampler, SamplerType, TPESampler, create_sampler},
    pruners::{create_pruner, NoPruner, Pruner, PrunerConfig},
};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Result of a single trial
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialResult {
    /// Trial number
    pub trial_id: usize,
    /// Parameters used
    pub params: TrialParams,
    /// Objective value
    pub value: f64,
    /// Trial duration in seconds
    pub duration_secs: f64,
    /// Whether trial was pruned
    pub pruned: bool,
    /// Additional metrics
    pub metrics: std::collections::HashMap<String, f64>,
    /// Intermediate `(step, value)` reports made while the trial ran
    /// (empty for objectives run through [`HyperOptX::optimize`]).
    #[serde(default)]
    pub intermediate_values: Vec<(usize, f64)>,
}

/// Handle passed to an objective run by [`HyperOptX::optimize_with_pruner`].
///
/// The objective calls [`TrialReporter::report`] after each step (for example
/// each cross-validation fold) and should stop and return as soon as it
/// returns `true`.
pub struct TrialReporter<'a> {
    trial_id: usize,
    pruner: &'a mut dyn Pruner,
    values: Vec<(usize, f64)>,
    pruned: bool,
}

impl TrialReporter<'_> {
    /// Report an intermediate value; returns `true` if the trial should be pruned.
    pub fn report(&mut self, step: usize, value: f64) -> bool {
        self.pruner.report(self.trial_id, step, value);
        self.values.push((step, value));
        if self.pruner.should_prune(self.trial_id, step, value, &Default::default()) {
            self.pruned = true;
        }
        self.pruned
    }
}

/// Study containing all trials
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Study {
    /// All trial results
    pub trials: Vec<TrialResult>,
    /// Best trial index
    pub best_trial_idx: Option<usize>,
    /// Total duration
    pub total_duration_secs: f64,
    /// Optimization direction
    pub direction: OptimizeDirection,
}

impl Study {
    /// Create a new study
    pub fn new(direction: OptimizeDirection) -> Self {
        Self {
            trials: Vec::new(),
            best_trial_idx: None,
            total_duration_secs: 0.0,
            direction,
        }
    }

    /// Get the best trial
    pub fn best_trial(&self) -> Option<&TrialResult> {
        self.best_trial_idx.map(|idx| &self.trials[idx])
    }

    /// Get the best value
    pub fn best_value(&self) -> Option<f64> {
        self.best_trial().map(|t| t.value)
    }

    /// Get the best parameters
    pub fn best_params(&self) -> Option<&TrialParams> {
        self.best_trial().map(|t| &t.params)
    }

    /// Add a trial result
    pub fn add_trial(&mut self, result: TrialResult) {
        let idx = self.trials.len();
        
        // Update best trial
        let is_better = match self.best_trial_idx {
            None => true,
            Some(best_idx) => {
                let best_val = self.trials[best_idx].value;
                match self.direction {
                    OptimizeDirection::Minimize => result.value < best_val,
                    OptimizeDirection::Maximize => result.value > best_val,
                }
            }
        };

        if is_better && !result.pruned {
            self.best_trial_idx = Some(idx);
        }

        self.trials.push(result);
    }
}

/// Main hyperparameter optimizer
pub struct HyperOptX {
    config: OptimizationConfig,
    search_space: SearchSpace,
    sampler: Box<dyn Sampler>,
    study: Study,
}

impl HyperOptX {
    /// Create a new optimizer
    pub fn new(config: OptimizationConfig, search_space: SearchSpace) -> Self {
        let minimize = matches!(config.direction, OptimizeDirection::Minimize);
        // Honour `config.n_startup_trials` for TPE; `create_sampler` alone always
        // uses TPESampler's hard-coded 10 startup (purely random) trials.
        let sampler: Box<dyn Sampler> = match config.sampler {
            SamplerType::TPE => Box::new(
                TPESampler::new(config.random_state)
                    .with_n_startup(config.n_startup_trials)
                    .with_minimize(minimize),
            ),
            _ => create_sampler(config.sampler.clone(), config.random_state, minimize),
        };
        let study = Study::new(config.direction.clone());

        Self {
            config,
            search_space,
            sampler,
            study,
        }
    }

    /// Run optimization with an objective function
    pub fn optimize<F>(&mut self, objective: F) -> Result<&Study>
    where
        F: Fn(&TrialParams) -> Result<f64> + Sync,
    {
        self.run(&mut NoPruner, move |p, _| objective(p))
    }

    /// Run optimization with an objective that reports intermediate values.
    ///
    /// The pruner comes from `pruner` when `config.pruning` is true, otherwise
    /// no trial is pruned. Trials run sequentially. A trial the pruner stops is
    /// recorded with `pruned = true` and its last reported value, and is not
    /// fed back to the sampler.
    pub fn optimize_with_pruner<F>(&mut self, pruner: PrunerConfig, objective: F) -> Result<&Study>
    where
        F: Fn(&TrialParams, &mut TrialReporter) -> Result<f64> + Sync,
    {
        let minimize = matches!(self.config.direction, OptimizeDirection::Minimize);
        let mut pruner = if self.config.pruning {
            create_pruner(pruner, minimize)
        } else {
            Box::new(NoPruner)
        };
        self.run(pruner.as_mut(), objective)
    }

    fn run<F>(&mut self, pruner: &mut dyn Pruner, objective: F) -> Result<&Study>
    where
        F: Fn(&TrialParams, &mut TrialReporter) -> Result<f64> + Sync,
    {
        let start = Instant::now();
        let timeout = self.config.timeout_secs;
        let n_trials = self.config.n_trials;
        let patience = self.config.early_stopping_patience;
        
        let mut trials_without_improvement = 0;
        let mut history: Vec<(TrialParams, f64)> = Vec::new();

        for trial_id in 0..n_trials {
            // Check timeout
            if let Some(t) = timeout {
                if start.elapsed().as_secs_f64() > t {
                    if self.config.verbose {
                        println!("Timeout reached after {} trials", trial_id);
                    }
                    break;
                }
            }

            // Check early stopping
            if let Some(p) = patience {
                if trials_without_improvement >= p {
                    if self.config.verbose {
                        println!("Early stopping after {} trials without improvement", p);
                    }
                    break;
                }
            }

            let trial_start = Instant::now();

            // Sample parameters
            let params = self.sampler.sample(&self.search_space, &history);

            // Evaluate objective
            let mut reporter = TrialReporter {
                trial_id,
                pruner: &mut *pruner,
                values: Vec::new(),
                pruned: false,
            };
            let outcome = objective(&params, &mut reporter);
            let (intermediate_values, was_pruned) = (reporter.values, reporter.pruned);
            let result = match outcome {
                _ if was_pruned => {
                    trials_without_improvement += 1;
                    let last = intermediate_values.last().map_or(f64::NAN, |v| v.1);
                    TrialResult {
                        trial_id,
                        params,
                        value: last,
                        duration_secs: trial_start.elapsed().as_secs_f64(),
                        pruned: true,
                        metrics: std::collections::HashMap::new(),
                        intermediate_values,
                    }
                }
                Ok(value) => {
                    history.push((params.clone(), value));

                    let trial = TrialResult {
                        trial_id,
                        params,
                        value,
                        duration_secs: trial_start.elapsed().as_secs_f64(),
                        pruned: false,
                        metrics: std::collections::HashMap::new(),
                        intermediate_values,
                    };

                    // Check if this is an improvement
                    let is_improvement = match self.study.best_value() {
                        None => true,
                        Some(best) => match self.config.direction {
                            OptimizeDirection::Minimize => value < best - self.config.min_improvement,
                            OptimizeDirection::Maximize => value > best + self.config.min_improvement,
                        },
                    };

                    if is_improvement {
                        trials_without_improvement = 0;
                    } else {
                        trials_without_improvement += 1;
                    }

                    trial
                }
                Err(_e) => {
                    // Trial failed - mark as pruned with worst value
                    let worst_val = match self.config.direction {
                        OptimizeDirection::Minimize => f64::INFINITY,
                        OptimizeDirection::Maximize => f64::NEG_INFINITY,
                    };

                    // An erroring trial is treated the same as a non-improving
                    // trial for early-stopping patience, otherwise a run whose
                    // objective repeatedly errors never triggers early stopping.
                    trials_without_improvement += 1;

                    TrialResult {
                        trial_id,
                        params,
                        value: worst_val,
                        duration_secs: trial_start.elapsed().as_secs_f64(),
                        pruned: true,
                        metrics: std::collections::HashMap::new(),
                        intermediate_values,
                    }
                }
            };

            if self.config.verbose {
                let status = if result.pruned { "PRUNED" } else { "" };
                println!(
                    "Trial {}: value={:.6} {} (best={:.6})",
                    trial_id,
                    result.value,
                    status,
                    self.study.best_value().unwrap_or(result.value)
                );
            }

            self.study.add_trial(result);
        }

        self.study.total_duration_secs = start.elapsed().as_secs_f64();

        Ok(&self.study)
    }

    /// Get the study results
    pub fn study(&self) -> &Study {
        &self.study
    }

    /// Save study to file
    pub fn save_study(&self, path: &str) -> Result<()> {
        let json = serde_json::to_string_pretty(&self.study)?;
        std::fs::write(path, json)?;
        Ok(())
    }

    /// Load study from file
    pub fn load_study(path: &str) -> Result<Study> {
        let json = std::fs::read_to_string(path)?;
        let study: Study = serde_json::from_str(&json)?;
        Ok(study)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quadratic_objective(params: &TrialParams) -> Result<f64> {
        let x = params.get("x").and_then(|p| p.as_float()).unwrap_or(0.0);
        let y = params.get("y").and_then(|p| p.as_float()).unwrap_or(0.0);
        Ok(x * x + y * y) // Minimum at (0, 0)
    }

    #[test]
    fn test_optimizer_creation() {
        let config = OptimizationConfig::new();
        let space = SearchSpace::new()
            .float("x", -10.0, 10.0)
            .float("y", -10.0, 10.0);

        let optimizer = HyperOptX::new(config, space);
        assert!(optimizer.study().trials.is_empty());
    }

    #[test]
    fn test_optimization() {
        let config = OptimizationConfig::new()
            .with_n_trials(20)
            .with_direction(OptimizeDirection::Minimize);

        let space = SearchSpace::new()
            .float("x", -5.0, 5.0)
            .float("y", -5.0, 5.0);

        let mut optimizer = HyperOptX::new(config, space);
        let study = optimizer.optimize(quadratic_objective).unwrap();

        assert_eq!(study.trials.len(), 20);
        assert!(study.best_value().is_some());
        
        // Best value should be reasonably close to 0 (minimum)
        assert!(study.best_value().unwrap() < 25.0); // x^2 + y^2 < 25
    }

    #[test]
    fn test_early_stopping() {
        let config = OptimizationConfig::new()
            .with_n_trials(100)
            .with_direction(OptimizeDirection::Minimize);

        let space = SearchSpace::new().float("x", 0.0, 1.0);

        // Objective that always returns same value
        let constant_objective = |_: &TrialParams| -> Result<f64> { Ok(1.0) };

        let mut optimizer = HyperOptX::new(config, space);
        let study = optimizer.optimize(constant_objective).unwrap();

        // Should stop early due to no improvement
        assert!(study.trials.len() < 100);
    }

    #[test]
    fn test_pruner_stops_bad_trials() {
        let config = OptimizationConfig::new()
            .with_n_trials(12)
            .with_direction(OptimizeDirection::Minimize);
        let mut config = config;
        config.early_stopping_patience = None;
        config.verbose = false;
        let space = SearchSpace::new().float("x", 0.0, 10.0);
        let mut optimizer = HyperOptX::new(config, space);
        let pruner = PrunerConfig::Median { n_startup_trials: 3, n_warmup_steps: 0 };
        let study = optimizer
            .optimize_with_pruner(pruner, |p, rep| {
                let x = p.get("x").and_then(|v| v.as_float()).unwrap_or(0.0);
                let mut last = 0.0;
                for step in 0..4 {
                    last = x + step as f64 * 0.01;
                    if rep.report(step, last) {
                        break;
                    }
                }
                Ok(last)
            })
            .unwrap();
        assert_eq!(study.trials.len(), 12);
        let pruned = study.trials.iter().filter(|t| t.pruned).count();
        assert!(pruned > 0, "median pruner should prune some trials");
        // Pruned trials stop at their first report; completed ones report all 4 steps.
        for t in &study.trials {
            assert_eq!(t.intermediate_values.len(), if t.pruned { 1 } else { 4 });
        }
        assert!(!study.best_trial().unwrap().pruned);
    }

    #[test]
    fn test_pruning_disabled_runs_all_steps() {
        let mut config = OptimizationConfig::new().with_n_trials(8).with_direction(OptimizeDirection::Minimize);
        config.pruning = false;
        config.early_stopping_patience = None;
        config.verbose = false;
        let mut optimizer = HyperOptX::new(config, SearchSpace::new().float("x", 0.0, 1.0));
        let study = optimizer
            .optimize_with_pruner(PrunerConfig::default(), |p, rep| {
                let x = p.get("x").and_then(|v| v.as_float()).unwrap_or(0.0);
                for step in 0..3 {
                    rep.report(step, x);
                }
                Ok(x)
            })
            .unwrap();
        assert!(study.trials.iter().all(|t| !t.pruned && t.intermediate_values.len() == 3));
    }

    #[test]
    fn test_tpe_honours_n_startup_trials() {
        let run = |n_startup: usize| {
            let mut config = OptimizationConfig::new()
                .with_n_trials(10)
                .with_direction(OptimizeDirection::Maximize);
            config.n_startup_trials = n_startup;
            config.early_stopping_patience = None;
            config.verbose = false;
            let mut optimizer = HyperOptX::new(config, SearchSpace::new().int("x", 0, 1000));
            let study = optimizer
                .optimize(|p| Ok(p.get("x").and_then(|v| v.as_int()).unwrap_or(0) as f64))
                .unwrap();
            study
                .trials
                .iter()
                .map(|t| t.params.get("x").and_then(|v| v.as_int()).unwrap())
                .collect::<Vec<_>>()
        };
        let (early, late) = (run(3), run(10));
        assert_eq!(early[..3], late[..3], "startup trials are the same random stream");
        assert_ne!(early[3..], late[3..], "TPE must leave startup after n_startup_trials");
    }
}
