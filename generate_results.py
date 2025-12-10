from scipy.special import lambertw

from util import *
from agent import *
from joblib import Parallel, delayed

# 14 m4 can do approx 171 simulations per min

def run_test(disease, entry_quarantine_duration, test_on_entry, test_sensitivity, n_samples=1, parallel:bool|int=False):
    if n_samples > 1:
        if parallel is not False:
            r = Parallel(n_jobs=parallel, verbose=10)(delayed(run_test)(disease, entry_quarantine_duration, test_on_entry, test_sensitivity) for i in range(n_samples))
        else:
            r = (run_test(disease, entry_quarantine_duration, test_on_entry, test_sensitivity) for i in range(n_samples))
        avg = sum(r, Results(0,0)) / n_samples
        return avg


    w = World(2, 1000, disease)
    w.pops[1].entry_quarantine_duration = entry_quarantine_duration
    w.pops[1].quarantine_end_policy = ExtendIfPositive(1)
    w.pops[1].test_on_entry = test_on_entry
    w.test_parameters = Test(test_sensitivity, 1)
    return get_results(w, 20, 160, 1)


def effect_of_quarantine_time_with_perfect_sensitivity(disease):
    return Parallel(n_jobs=-1, verbose=10)(delayed(lambda q: (q, run_test(disease, q, True, 1, 20)))(i) for i in range(31))

def effect_of_no_test(disease):
    return run_test(disease, 0, False, 1, 100, -1)

def effect_of_perfect_test_no_quarantine(disease):
    return run_test(disease, 0, True, 1, 100, -1)

def effect_of_quarantine_time_and_sensitivity_full(disease):
    days = list(range(31))
    sensitivities = list(range(0, 101))
    parameters = [(d, s) for d in days for s in sensitivities]
    r = Parallel(n_jobs=-1, verbose=10)(delayed(lambda q: (q, run_test(disease, q[0], True, q[1] / 100, 1)))(i) for i in parameters)
    return [T(T(e[0]), e[1]) for e in r]

@scache
def effect_of_quarantine_time_with_perfect_sensitivity_cov1(): return effect_of_quarantine_time_with_perfect_sensitivity(Cov1)
@scache
def effect_of_no_test_cov1(): return effect_of_no_test(Cov1)
@scache
def effect_of_perfect_test_no_quarantine_cov1(): return effect_of_perfect_test_no_quarantine(Cov1)
@scache
def effect_of_quarantine_time_and_sensitivity_full_cov1(): return effect_of_quarantine_time_and_sensitivity_full(Cov1)

@scache
def effect_of_quarantine_time_with_perfect_sensitivity_cov2(): return effect_of_quarantine_time_with_perfect_sensitivity(Cov2)
@scache
def effect_of_no_test_cov2(): return effect_of_no_test(Cov2)
@scache
def effect_of_perfect_test_no_quarantine_cov2(): return effect_of_perfect_test_no_quarantine(Cov2)
@scache
def effect_of_quarantine_time_and_sensitivity_full_cov2(): return effect_of_quarantine_time_and_sensitivity_full(Cov2)

@scache
def effect_of_quarantine_time_with_perfect_sensitivity_flu(): return effect_of_quarantine_time_with_perfect_sensitivity(Flu)
@scache
def effect_of_no_test_flu(): return effect_of_no_test(Flu)
@scache
def effect_of_perfect_test_no_quarantine_flu(): return effect_of_perfect_test_no_quarantine(Flu)
@scache
def effect_of_quarantine_time_and_sensitivity_full_flu(): return effect_of_quarantine_time_and_sensitivity_full(Flu)

@scache
def effect_of_quarantine_time_with_perfect_sensitivity_ebola(): return effect_of_quarantine_time_with_perfect_sensitivity(Ebola)
@scache
def effect_of_no_test_ebola(): return effect_of_no_test(Ebola)
@scache
def effect_of_perfect_test_no_quarantine_ebola(): return effect_of_perfect_test_no_quarantine(Ebola)
@scache
def effect_of_quarantine_time_and_sensitivity_full_ebola(): return effect_of_quarantine_time_and_sensitivity_full(Ebola)

def get_effect_of_quarantine_time_with_perfect_sensitivity(d: Disease): return globals()[f"effect_of_quarantine_time_with_perfect_sensitivity_{d.__name__.lower()}"]()
def get_effect_of_no_test(d: Disease): return globals()[f"effect_of_no_test_{d.__name__.lower()}"]()
def get_effect_of_perfect_test_no_quarantine(d: Disease): return globals()[f"effect_of_perfect_test_no_quarantine_{d.__name__.lower()}"]()
def get_effect_of_quarantine_time_and_sensitivity_full(d: Disease): return globals()[f"effect_of_quarantine_time_and_sensitivity_full_{d.__name__.lower()}"]()

def run_base_tests(d:Disease):
    while globals()[f"effect_of_quarantine_time_with_perfect_sensitivity_{d.__name__.lower()}"].n_runs() < 3:
        globals()[f"effect_of_quarantine_time_with_perfect_sensitivity_{d.__name__.lower()}"].run()
    globals()[f"effect_of_no_test_{d.__name__.lower()}"]()
    globals()[f"effect_of_perfect_test_no_quarantine_{d.__name__.lower()}"]()
    globals()[f"effect_of_quarantine_time_and_sensitivity_full_{d.__name__.lower()}"]()

def run_quarantine_sensitivity_sample():
    # for d in [Cov2, Flu, Ebola]:
    for d in [Flu]:
        globals()[f"effect_of_quarantine_time_and_sensitivity_full_{d.__name__.lower()}"].run()

if __name__ == "__main__":
    # run_base_tests(Cov2)
    # run_base_tests(Flu)
    # run_base_tests(Ebola)
    while True:
        run_quarantine_sensitivity_sample()
    pass

