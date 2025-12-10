import marimo

__generated_with = "0.18.3"
app = marimo.App(width="full")


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    return np, plt


@app.cell
def _():
    from agent import INFECTED, RECOVERED, SUSCEPTIBLE, World, step, ExtendIfPositive, simulate, Test
    from disease import Cov1, Cov2, Flu, Ebola
    from util import savefig
    return (
        Cov1,
        Cov2,
        Ebola,
        ExtendIfPositive,
        Flu,
        INFECTED,
        RECOVERED,
        SUSCEPTIBLE,
        Test,
        World,
        savefig,
        simulate,
    )


@app.cell
def _(
    Cov1,
    Cov2,
    Ebola,
    ExtendIfPositive,
    Flu,
    INFECTED,
    RECOVERED,
    SUSCEPTIBLE,
    Test,
    World,
    np,
    plt,
    run,
    savefig,
    simulate,
    time,
):
    def _gen_run(disease, quarantine_days, duration, dt=1):
        pop_size = 1000
        w = World(2, pop_size, disease)
        w.pops[1].entry_quarantine_duration = quarantine_days
        w.pops[1].quarantine_end_policy = ExtendIfPositive(1)
        w.pops[1].test_on_entry = True
        w.travel_prob *= len(w.pops)-1
        w.test_parameters = Test(0.9, 1)
        print(f"{w.transmission_prob = }")
        outbreak_size = 20
        w.outbreak(outbreak_size)

        start_time = time.time()
        T, ws = simulate(w, duration, 1)
        runtime = time.time()-start_time
        print(f"Total runtime: {runtime:.2f}s ({runtime/duration:.4f}s/ts)")

        S = np.array([[len([a for a in p.agents if a.state == SUSCEPTIBLE])    for p in w.pops] for w in ws])
        I = np.array([[len([a for a in p.agents if a.state == INFECTED])       for p in w.pops] for w in ws])
        R = np.array([[len([a for a in p.agents if a.state == RECOVERED])      for p in w.pops] for w in ws])
        Q = np.array([[len(p.quarantined)                                      for p in w.pops] for w in ws])
        QI = np.array([[len([a for a in p.quarantined if a.state == INFECTED]) for p in w.pops] for w in ws])
        I_total = I+QI

        S,I,R,Q,QI,I_total = (a/float(pop_size) for a in (S,I,R,Q,QI,I_total))

        n_pops = S.shape[1]
        fig, axs = plt.subplots(nrows=int(n_pops/2+0.5),ncols=2,figsize=(15,5*int(n_pops/2+0.5)))
        axs = axs.flatten()[:n_pops]
        labels = [
            "Outbreak Population",
            "No Travel Restriction Population",
            "Test on Entry Population",
            "Test and Quarantine on Entry Population",
        ]
        for i,ax in enumerate(axs):
            ax.plot(T,S[:,i], label=f"S", color="C0")
            ax.plot(T,I[:,i], label=f"I", color="C1")
            ax.plot(T,R[:,i], label=f"R", color="C2")
            if ws[0].pops[i].entry_quarantine_duration:
                ax.plot(T,Q[:,i], label=f"Q", color="k")
                ax.plot(T,I_total[:,i], label=f"Q[I]+I", color="C3")
            ax.set_xlabel('time')
            ax.set_ylabel('population')
            ax.legend()
            ax.set_ylim(bottom=0)
            ax.set_xlim(left=0)
            ax.set_title(f"{disease.__name__} SIR Pop {i+1}")
        savefig(f"single_simulation_{disease.__name__}")
        with open(f"out.nosync/single_simulation_{disease.__name__}_paremeters.txt", "w") as f:
            print(f"{disease.__name__ = }", file=f)
            print(f"{pop_size = }", file=f)
            print(f"{quarantine_days = }", file=f)
            print(f"{w.pops[1].quarantine_end_policy = }", file=f)
            print(f"{w.pops[1].test_on_entry = }", file=f)
            print(f"{w.travel_prob = }", file=f)
            print(f"{w.test_parameters = }", file=f)
            print(f"{outbreak_size = }", file=f)
        plt.show()

        if disease != Cov1: return

        average_contacts = [np.average([a._n_contacted_per_step for p in w.pops for a in p.agents]) for w in ws]
        total_contacts = [np.sum([a._n_contacted_per_step for p in w.pops for a in p.agents]) for w in ws]
        total_pop = [sum(len(p.agents)+len(p.quarantined) for p in w.pops) for w in ws]

        fig, axs = plt.subplots(nrows=1,ncols=3,figsize=(15,3))
        ax = axs[0]
        ax.plot(T[1:], average_contacts[1:])
        ax.hlines(ws[0].contacts, 1, T[-1], label="Expected", ls="--")
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
        ax.set_title(f"Average contacts per person")

        ax = axs[1]
        ax.plot(T[1:], total_contacts[1:])
        ax.hlines(ws[0].contacts * sum(len(p.agents) for p in ws[0].pops), 1, T[-1], label="Expected", ls="--")
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
        ax.set_title(f"Total Contacts")

        ax = axs[2]
        ax.plot(T, total_pop)
        ax.hlines(sum(len(p.agents) for p in ws[0].pops), 1, T[-1], label="Expected", ls="--")
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
        ax.set_title(f"Total Population")

        plt.show()

    @run
    def _():
        _gen_run(Cov2, 4, 100)
        _gen_run(Flu, 3, 60)
        _gen_run(Ebola, 6, 160)
        _gen_run(Cov1, 5, 160)
    return


@app.cell
def _(Cov1, Cov2, Ebola, Flu, np, plt, run, savefig):
    def _figs(d, detect_prob=False):
        import generate_results
        r = generate_results.get_effect_of_quarantine_time_with_perfect_sensitivity(d)

        Q = [r[0] for r in r]
        T = [r[1].time_of_epidemic_peak for r in r]
        S = [r[1].epidemic_peak_size for r in r]
        S = np.array(S)/1000.0

        fig, axs = plt.subplots(nrows=1,ncols=2,figsize=(15,5))
        ax1 = axs[0]
        ax2 = ax1.twinx()

        ax1.plot(Q, T, '-', color='C3')
        ax2.plot(Q, S, 'k-')

        if detect_prob:
            ax3 = ax1.twinx()
            ax3.spines.right.set_position(("axes", 1.15))
            pdf, ranges = np.histogram([y for y in (d().time_first_detectable for _ in range(100000)) if y is not None], 100, density=True)
            cpdf = np.cumsum(pdf)
            cpdf = (cpdf - cpdf.min()) / (cpdf.max() - cpdf.min())
            cpdfp, = ax3.plot(ranges[1:], cpdf)
            ax3.set_ylabel("Detectable Probability")
            # ax3.tick_params(axis='y', colors=cpdfp.get_color())
            ax3.yaxis.label.set_color(cpdfp.get_color())

        ax1.set_ylabel('Time of Epidemic Peak (days)', color='C3')
        ax2.set_ylabel('Epidemic Peak Size', color='k')
        ax1.set_xlabel('Quarantine Duration (days)')
        ax1.set_title(f'Effect of Quarantine Time with Perfect Sensitivity for {d.__name__}')



        nt = generate_results.get_effect_of_no_test(d)
        pt = generate_results.get_effect_of_perfect_test_no_quarantine(d)
        ax1 = axs[1]
        ax2 = ax1.twinx()

        bar_peak = ax1.bar(["No Test", "Perfect Test"], np.array([nt.epidemic_peak_size, pt.epidemic_peak_size])/1000.0, align='edge', width=-0.3, color="C0")
        bar_time = ax2.bar(["No Test", "Perfect Test"], [nt.time_of_epidemic_peak, pt.time_of_epidemic_peak], align='edge', width=0.3, color="C1")

        ax1.set_ylabel('Epidemic Peak Size', color='C0')
        ax2.set_ylabel('Time of Epidemic Peak (days)', color='C1')
        ax1.set_title(f'Effect of Test with Perfect Sensitivity for {d.__name__}')

        peak_size_improvement = (nt.epidemic_peak_size-pt.epidemic_peak_size)/nt.epidemic_peak_size*100
        peak_delay = pt.time_of_epidemic_peak-nt.time_of_epidemic_peak


        ax1.bar_label(bar_peak, ["", f"{-peak_size_improvement:.0f}%"], label_type='center', color="w", fontweight='bold', fontsize=12)
        ax2.bar_label(bar_time, ["", f"+{peak_delay:.0f} days"], label_type='center', color="w", fontweight='bold', fontsize=12)

        # for idx,rect in enumerate(bar_peak):
        #     print(rect)
        #     ax1.text(0.25, idx+.25, "hello", color = 'white')

        plt.tight_layout(w_pad=5)
        savefig(f'individual_effects_{"w_detect_prob_" if detect_prob else ""}{d.__name__}')
        plt.show()

        print(f"For {d.__name__}, a perfect test (without quarantine) reduces total epidemic size by {peak_size_improvement:.0f}% and on average delays the peak by {peak_delay:.0f} days.")

    @run
    def _():
        for detect_prob in [False, True]:
            for d in [Cov1, Cov2, Flu, Ebola]: _figs(d, detect_prob)
        # for d in [Cov1]: _figs(d)

        print("\n", "#"*80, "\n")
        print("Note how the effectiveness of the quarantine is correllated to Time First Detectable. In the example of Cov-1, a 14 day quarantine is optimal which corresponds to real life policies.")
        print()
    return


@app.cell
def _(Cov1, Cov2, Ebola, Flu, np, plt, run, savefig):
    def _figs(d):
        import generate_results
        for full in [True, False]:
            r = generate_results.get_effect_of_quarantine_time_and_sensitivity_full(d)

            # epidemic_peak_size    = np.zeros((31, 101 if full else 51))
            epidemic_peak_size    = np.zeros((31, 101))
            time_of_epidemic_peak = epidemic_peak_size.copy()
            iter = epidemic_peak_size.flat
            while iter.index < len(r):
                epidemic_peak_size[iter.coords]    = r[iter.index][1].epidemic_peak_size
                time_of_epidemic_peak[iter.coords] = r[iter.index][1].time_of_epidemic_peak
                next(iter)
            # print(epidemic_peak_size)
            # print(r)
            epidemic_peak_size /= 1000.0
            if not full:
                epidemic_peak_size = epidemic_peak_size[:,50:]
                time_of_epidemic_peak = time_of_epidemic_peak[:,50:]

            fig, axs = plt.subplots(nrows=1,ncols=2,figsize=(15,4))
            ax = axs[0]
            ax.set_ylabel('Quarantine Duration (days)')
            ax.set_xlabel('Test Sensitivity (%)')
            im = ax.imshow(epidemic_peak_size, origin='lower', extent=[0 if full else 50,100,0,30])
            cbar = plt.colorbar(im, ax=ax)
            cbar.ax.set_ylabel("Epidemic Peak Size", rotation=-90, va="bottom")

            ax = axs[1]
            ax.set_ylabel('Quarantine Duration (days)')
            ax.set_xlabel('Test Sensitivity (%)')
            im = ax.imshow(time_of_epidemic_peak, origin='lower', extent=[0 if full else 50,100,0,30])
            cbar = plt.colorbar(im, ax=ax)
            cbar.ax.set_ylabel("Time of Epidemic Peak (days)", rotation=-90, va="bottom")

            plt.suptitle(f'Combined Impact of Quarantine Time and Test Sensitivity for {d.__name__}', fontsize="xx-large")
            plt.tight_layout(w_pad=5)
            savefig(f"combined_effects_{d.__name__}_{'full' if full else '50'}")
            plt.show()

        if d == Cov1:
            print("\n", "#"*80, "\n")
            print("Even with low test sensitivities, a quarantine is very effective. Test provide only negligible improvement until a sensitivity of >92%, at which point they can reduce the duration of the quarantine.")

    @run
    def _():
        for d in [Cov1, Cov2, Flu, Ebola]: _figs(d)
    return


@app.cell
def _(np, plt, run, savefig):
    @run
    def _():
        from disease import plot_disease_stats, Flu, Ebola, Cov1, Cov2
        fig, axs = plt.subplots(nrows=1,ncols=1,figsize=(7,5))

        ax = axs
        infect_time = 100
        d = Cov1(infect_time)
        X = np.arange(infect_time, infect_time + d.infection_duration_range[1], 0.01)
        Xn = X-infect_time
        print(f"{d.time_of_infection     = }")
        print(f"{d.time_first_detectable = }")
        print(f"{d.time_of_peak          = }")
        print(f"{d.time_last_detectable  = }")
        print(f"{d.infectious_threshold  = }")
        print(f"{d.detectable_threshold  = }")
        print(f"{d.peak_viral_load       = }")
        ax.plot(Xn, [d.infectiousness(x) for x in X], label="Infectiousness")
        ax.plot(Xn, [d.viral_load(x) for x in X], label="Detectable Viral Load")
        ax.plot(Xn, [d.test_result(x) for x in X], label="Test Result")
        ax.plot(Xn, [d.is_infectious(x) for x in X], label="Infectious")
        ax.hlines(d.infectious_threshold, Xn[0], Xn[-1], label="Infectious Threshold", ls="--")
        ax.hlines(d.detectable_threshold, Xn[0], Xn[-1], label="Detectable Threshold", ls="--", colors="orange")
        ax.scatter([d.time_last_infectious], [d.infectious_threshold])
        ax.set_xlabel('Days From Infection')
        ax.set_ylabel('Viral Load (log10/ml)')
        ax.set_title('Disease Model')
        ax.set_ylim(bottom=0, top=d.peak_viral_load_range[1])
        ax.legend()

        savefig("disease_model")
        plt.show()

        plot_disease_stats(Cov1, True)
        plot_disease_stats(Cov2, True)
        plot_disease_stats(Flu, True)
        plot_disease_stats(Ebola, True)
    return


@app.cell
def _():
    import marimo as mo
    import time
    def run(f): return f()
    def unique_legend(ax):
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys())
    return run, time


if __name__ == "__main__":
    app.run()
