import optuna
from optuna.distributions import FloatDistribution
from optuna.distributions import IntDistribution
import optunahub


mod = optunahub.load_module(package="samplers/morbo")
space = {"x": FloatDistribution(-2, 2), "ribs": IntDistribution(1, 9, step=2)}
sampler = mod.MORBOSampler(search_space=space, seed=42)
study = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)


def objective(trial: optuna.Trial) -> tuple[float, float]:
    x = trial.suggest_float("x", -2, 2)
    ribs = trial.suggest_int("ribs", 1, 9, step=2)
    trial.set_constraint("limit", x * x - ribs / 2)
    return x * x + ribs / 10, (x - 1) ** 2 + 1 / ribs


study.optimize(objective, n_trials=30)
print(study.best_trials)
