import marimo

__generated_with = "0.15.2"
app = marimo.App(width="full")


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    import math
    from scipy.optimize import fsolve
    from scipy.linalg import eigvals
    return np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Forward Euler solver""")
    return


@app.cell
def _(np):
    def sir_og(s0, i0, pC, gamma, t_max, stepsize):
        r0 = np.zeros([len(s0)])
        T = np.arange(0,t_max+stepsize,stepsize)
        G = len(s0)
        s = np.zeros([len(T),G])
        i = np.zeros([len(T),G])
        r = np.zeros([len(T),G])

        for idx,t in enumerate(T):
            if idx==0:
                s[idx] = s0
                i[idx] = i0
                r[idx] = r0
            else:
                Q = np.diag(s[idx-1,:]) @ pC @ i[idx-1,:]
                ds_dt = -Q
                di_dt = Q - gamma*i[idx-1,:]
                dr_dt = gamma*i[idx-1,:]

                s[idx] = s[idx-1,:] + ds_dt * stepsize
                i[idx] = i[idx-1,:] + di_dt * stepsize
                r[idx] = r[idx-1,:] + dr_dt * stepsize

        return s, i, r, T
    return


@app.cell
def _(np):
    def sir(s0, i0, pC, gamma, t_max, stepsize):
        s0 = np.array(s0)
        i0 = np.array(i0)
        r0 = np.zeros([len(s0)])

        n_Is = int(1/gamma)*10 # Arbitrary

        T = np.arange(0,t_max+stepsize,stepsize)
        G = len(s0)
        S = np.zeros([len(T),G])
        Is = np.zeros([len(T),n_Is,G])
        I = np.zeros([len(T),G])
        R = np.zeros([len(T),G])

        S[0] = s0
        I[0] = i0
        Is[0][0] = i0
        R[0] = r0

        for i in range(1, len(T)):
            new_infections = np.diag(S[i-1,:]) @ pC @ np.sum(Is[i-1,:,:], 0)

            ds = -new_infections

            di = np.zeros([n_Is,G])
            di[0] = new_infections
            for g in range(1, n_Is): di[g] += gamma*n_Is * Is[i-1,g-1,:]
            for g in range(0, n_Is): di[g] -= gamma*n_Is * Is[i-1,g  ,:]



            dr = gamma*n_Is * Is[i-1,-1,:]

            S[i] = S[i-1,:] + ds * stepsize
            Is[i] = Is[i-1,:,:] + di * stepsize
            R[i] = R[i-1,:] + dr * stepsize

        I = np.sum(Is[:,:,:], 1)

        return S, I, R, T
    return (sir,)


@app.cell
def _(np, plt, run, sir):
    def Q1_sim():
        c = 0.45
        pC = np.array([[i/3*c]*4 for i in range(1,5)])
        # pC = np.diag([0.5]*4)
        # pC = np.diag(np.diag(pC))
        print(f"{pC=}")
        print(f"{pC>0=}")
        s,i,r,T = sir([0.999]*4,[0.001] + [0]*3, pC,0.3,30,0.01)
        return s, i, r, T

    @run
    def _():
        s,i,r,T = Q1_sim()
        fig, ax = plt.subplots()
        for g in range(4):
            ax.plot(T,i[:,g], color=(0.6+0.4*(1-g/3),0,0), linewidth=(g+1)/4*2, label=f"$i_{g+1   }(t)$")
        ax.set_xlabel('time')
        ax.set_ylabel('population portion')
        ax.legend()
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
        ax.set_title("Infected vs Time")
        plt.savefig('out.nosync/q1c.svg', bbox_inches='tight')
        plt.show()
    return


@app.cell
def _(np, plt, run):
    def viral_load(t, time_first_detectable, time_of_peak, time_last_detectable):
        v1 = (t-time_first_detectable)/(time_of_peak-time_first_detectable)
        v2 = 1-(t-time_of_peak)/(time_last_detectable-time_of_peak)
        return max(0, min(v1, v2))

    def cov1_viral_load(t):
        return viral_load(t, 9/2, (7+14)/2, (18+28)/2)

    def cov1_infect(t):
        threshold = 6.5/8.5
        vl = cov1_viral_load(t)
        return max(0, (vl-threshold)/(1-threshold))

    def cov1_test(t):
        return int(cov1_viral_load(t) > 0)

    cov1_R0 = 2.55

    @run
    def _():
        fig, axs = plt.subplots(nrows=1,ncols=2,figsize=(15,5))
        ax = axs[0]
        X = np.arange(0, 28, 0.1)
        ax.plot(X,[cov1_infect(x) for x in X], label="Infectiousness")
        ax.plot(X,[cov1_viral_load(x) for x in X], label="Detectable Viral Load")
        ax.plot(X,[cov1_test(x) for x in X], label="Test Result")
        ax.set_xlabel('Days From Infection')
        # ax.set_ylabel('population portion')
        ax.legend()
        # ax.set_ylim(bottom=0)
        # ax.set_title("Susceptible vs Time")

        # ax = axs[1]
        # P = [1,2,3,4]
        # p_t = [sum(P[g] * s[i,g] for g in range(4))/sum(s[i,:]) for i,t in enumerate(T)]
        # ax.plot(T,p_t, color="k")
        # ax.set_ylabel(r"$\overline{p}\,(t)$")
        # ax.set_xlabel('time')
        # ax.set_title("Average Relative Susceptibility")

        # plt.savefig('out.nosync/q1d.svg', bbox_inches='tight')
        plt.show()
    return


@app.cell
def _():
    import marimo as mo
    import joblib
    cache = joblib.Memory("out.nosync/joblib_cache", verbose=0).cache
    def run(f): return f()
    def unique_legend(ax):
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys())
    return mo, run


if __name__ == "__main__":
    app.run()
