# openmodelica-translator

System-level dynamics for LLMs, with OpenModelica and the Modelica Standard Library (MSL 4.0.0): a deterministic **translator plus checker**.

- **The LLM writes a study:** components from a curated MSL catalog with their parameters, the connections between their ports, the outputs wanted, the analysis and expected values.
- **The translator does the rest:** writes the Modelica model, checks it, compiles it once (cached by structure), runs it with every value applied from an override file (sweeps never recompile), reads the results, computes engineering quantities and checks everything.
- **Errors come back as fixes.**

It is part of [llm-translators](https://github.com/feranick/llm-translators), with build123d-translator (`b3dt`, CAD), fea-translator (`feat`, FEA), cfd-translator (`cfdt`, CFD) and lammps-translator (`lmpt`, atoms). They compute fields in one part; this one simulates the whole system over time (motors, drives, circuits, heat paths, controllers) and takes their results as lumped parameters (stiffness, mass, conductance).

| Thing | Value |
|---|---|
| Key = CLI | `omct` |
| MCP server | `omct-mcp` (port 8770 over HTTP) |
| Backend | OpenModelica 1.27.2 (`omc`; 1.27.1 before 2026-10-31), MSL 4.0.0 |
| Settings prefix | `OMCT_` |
| Output folder | `~/omct_runs` (`OMCT_OUT`) |

**Status:** v1 (M0-M8), V2 (coolant loops, DC machine, heat ports, events) and V3 (transient and quasi-static AC machines, nonlinear reference) done; 37 closed-form benchmarks pass with OpenModelica 1.27.2 on the four machines behind llm-translators' router (carbonio, mochi, spark1, spark2); 381 tests pass without OpenModelica. Development notes: planning.md; history: docs/history.md.

## Install

1. **OpenModelica and MSL 4.0.0** on the machine that runs the studies: llm-translators' [BACKENDS.md](https://github.com/feranick/llm-translators/blob/main/BACKENDS.md#openmodelica) (the official apt repository, then `installPackage(Modelica, "4.0.0+maint.om")` with OpenModelica's package manager), and a C compiler.
2. **The translator:** `./llmt install omct` in llm-translators (the shared venv; `./llmt tune omct` sets `OMCT_PROCS` and, with SLURM, `OMCT_EXECUTOR=slurm`). For development: `pip install -e ../llmt-runtime && pip install -e .[mcp,test]` (the translators' shared runtime first, `llmt-runtime>=2026.11.19.2`; or `pip install -r requirements-standalone.txt`). The executor (the SLURM layer, worker processes) and the MCP server's common code (stale checks, the tool wrapper, the log) come from llmt-runtime.
3. **Check:** `./llmt status` (omc and MSL ok), `./llmt test omct`, `./llmt bench omct`, `./llmt mcp test omct`.

## Use

```bash
omct format                              # the study format (kinds, parameters, analyses)
omct validate examples/studies.json      # static checks: every error says the fix
omct model examples/studies.json rlc_square_wave    # the generated model.mo, build.mos and params.txt
omct status                              # omc, MSL, the C compiler, the build cache
omct run examples/studies.json rlc_square_wave [--solver omc|ref]   # runs now; results in ~/omct_runs/run_*/
omct bench [NAMES...] [--solver omc|ref]  # the benchmarks with closed-form answers
omct status REQUEST | jobs [--active] | cancel REQUEST [NAMES]
omct images STUDY_FOLDER                  # pictures of a finished study again
```

A run writes `<OMCT_OUT>/run_<date>_<time>_<id>/<study>/`: `model.mo`, `params.txt` (every value), `sim.log`, `result.mat` (MAT v4), `linearized_model.mo` (linearize), and `<study>.json` (the result). Compiled models live in the build cache, `<OMCT_OUT>/.cache/<hash>/`, keyed by the model's structure: a study that changes only values reuses the build (one compile of ~1-2 s on mochi; a run of a small model takes ~0.1 s).

## Running on SLURM

With `OMCT_EXECUTOR=slurm` (llm-translators' docs/EXECUTION.md), a study whose estimate is at least `OMCT_SLURM_MIN_MINUTES` (1) becomes one SLURM job; most single studies take seconds and stay in the local pool, big sweeps go to the queue. A study's `run.queue` true/false forces either way.

- **Sizing** (`executor.py`, kind *threads*): `--ntasks=1 --cpus-per-task=N`, N = the sweep points it can run at once (≤ points, `run.procs` or `OMCT_PROCS`), at least `OMCT_COMPILE_PROCS` (4) when the model is not in the build cache yet. Inside the job `SLURM_CPUS_PER_TASK` sets the sweep's threads; each simulation is single-threaded (`OMP_NUM_THREADS=1`).
- **Clusters of several nodes** (the sparks): `OMCT_SLURM_NODE` = `local` (default: every job gets `--nodelist=<this node>`, found from `scontrol -o show node` by host name or address); a job asks for at most this node's CPUs (with `any`, the largest node's), `any` (SLURM chooses; shared home folders only) or a node list; a `--nodelist`/`-w` in `OMCT_SLURM_ARGS` wins; one-node clusters add nothing. `status.executor.node` reports `{setting, nodelist, cluster_nodes}`. A job that went to another node and left no `job.log` says so.
- **Sweeps' time limits:** once a build has measured a point, a SLURM sweep's points each get min(timeout, max(`OMCT_SWEEP_POINT_MIN_S` 120 s, `OMCT_SWEEP_POINT_FACTOR` 20 × the measured point)) and the job's limit counts that; a study's `run.timeout_s` keeps the full timeout.
- **Memory:** `OMCT_SLURM_MEM` auto = 1 GB + 256 MB per CPU, never above the node's memory (or a size, or none); `run.mem` wins, then a `--mem`/`--mem-per-cpu` in `OMCT_SLURM_ARGS` (split like a shell: `"--mem=8G --nodelist=spark-5da5"` or `"--mem 8G -w spark-5da5"`). The job's `--mem` is written in `job.sh`.
- **The SLURM layer is llmt-runtime's** (from 2026.11.09.2): settings, the machine, time limits, `job.sh` and `job.json`, submission, states, the queue's CPUs, `cancel`. omct's sizing (CPUs, memory, a sweep's rounds, estimates), validation, the progress of a study and the `PYTHONPATH` line reach it as hooks (`runtime.py`).
- **A slow or stopped controller:** every tool still ends within its `wait_s` (≤ 50 s): `sbatch` gets 15 s (and 5 s more to find a job a slow controller took after `sbatch` gave up) and a timeout fails the request's other studies at once (for 30 s); `squeue`/`sacct` get 15 s, `scontrol`/`sinfo` 10 s, and `study_status` starts no check it could not finish in time. A failed `scontrol` is asked again after 5 s; a failed MSL check next time.
- **Time** (`OMCT_SLURM_TIME`, llmt-runtime's meanings): `timeout` (default): the runs' timeouts + 10 min; a sweep runs its first point alone and the others N at a time, each with the timeout, so its limit is ceil(rounds × timeout / 60) + 10; `estimate`: max(`OMCT_SLURM_TIME_MIN` 20, 3 × estimate + 10), at most `timeout`, each run's own timeout then (limit − 10 min) / rounds (`job.json` `timeout_s`); `max`: the partition's limit; or minutes. Estimates: the build (0 on a cache hit) plus every point at the cache's measured seconds per interval (`runs.json`), else a cautious 2e-5 s per interval.
- **Per-study `run`:** `{timeout_s, mem, procs, queue}` within `OMCT_MAX_TIMEOUT`, `OMCT_MAX_MEM`, `OMCT_MAX_PROCS` (validation refuses more, naming the variable).
- **`run.after`** (llmt-runtime ≥ 2026.11.18.2): `"after": "<request>/<study>" | "<study>" | [...]`, `"after_mode": "any" | "ok"`: the study (a sweep as a whole) waits until those runs of this machine have ended; validation checks that they exist, that it does not wait for itself, and the mode; `jobs()` and `study_status` show it `waiting`. Such a study is always a SLURM job, whatever its estimate; `run.after` is refused with `OMCT_EXECUTOR=local` or `queue: false`. `cancel(..., at="job_end")`: running jobs finish, nothing queued after them starts.
- **What a submission writes:** `<request>/<study>/job.sh` (a complete script: `sbatch job.sh` reruns it), `job.json` (id, CPUs, time, memory, estimate), `job.log`; the job runs `omct run-study REQUEST NAME`.
- **States** from the files and one `squeue` per request: queued (reason, ahead by priority, expected start), running (stage, points done, elapsed), done, and the final ones from `sacct` or `job.log` without accounting: timed_out, out_of_memory, cancelled, failed (written as the study's result; also for a job `squeue` still lists in a final state). `could not submit` when `sbatch` fails: never a silent local fallback.
- **Tools:** `jobs` (recent requests from any conversation, the queue of `omct:` jobs, the machine's CPUs), `cancel` (scancel + flag files), `run_benchmarks` returns at once and `bench_status` collects.
- **Run record** in every result: `execution: {executor: slurm | local | by hand, slurm_job, procs_requested, procs_used, mpi: null, limits: {timeout_s, mem, from_study}}`.

## A study

```json
{
 "components": {
   "V":   {"kind": "step_voltage", "V": 12, "startTime": 0.001},
   "R":   {"kind": "resistor", "R": 10},
   "L":   {"kind": "inductor", "L": "10 mH"},
   "C":   {"kind": "capacitor", "C": "100 uF", "v0": 0},
   "gnd": {"kind": "ground"}
 },
 "connect": [["V.p", "R.p"], ["R.n", "L.p"], ["L.n", "C.p"], ["C.n", "gnd"], ["V.n", "gnd"]],
 "outputs": {"v_C": "C.v", "i": "L.i"},
 "analysis": {"kind": "transient", "stop_time": 0.05, "intervals": 2000},
 "derived": [{"kind": "step", "signal": "v_C", "t0": 0.001}],
 "expect": [{"quantity": "derived.v_C.final", "value": 12, "tol": 1e-3}]
}
```

- **Components** are catalog kinds (`omct format` lists them with ports, parameters, units, defaults, variables and initial values) or `"msl": "<class path>"` for a class in the catalog. Names are identifiers. Composite kinds are built from MSL classes: `dc_motor` (armature R + L + `RotationalEMF` k + rotor inertia J + viscous friction d) and `convection` (`Convection` with a constant `Gc` = h·A).
- **Three-phase** (`Modelica.Electrical.Polyphase`, m = 3): a port type `plug` (three pins; plugs connect phase by phase), `ac_voltage` (symmetric sine, `V_rms` per phase, `f`, `phase`), `star` (star point `pin_n` grounded or floating), `delta`, `plug_to_pin`, `ac_resistor`, `ac_inductor`, `ac_capacitor` (per-phase initial values: one number or a list; the free ones are fixed, e.g. two of three currents into a floating star), sensors `ac_current_rms` (I), `ac_voltage_rms` (V), `ac_power` (P, Q from space phasors). Values given once are applied to each phase (`R={10, 10, 10}` in the model, `R[1]`... at run time). The reference covers these networks per phase; quasi-RMS and power outputs are computed from its solution.
- **AC machines** (`Modelica.Electrical.Machines.BasicMachines`, transient space-phasor models, m = 3), each with its terminal box (`terminal`: `Y` | `D`): `induction_machine` (IM_SquirrelCage: `p`, `fsNominal`, `Rs`, `Lssigma`, `Lm`, `Lrsigma`, `Rr` per phase as in the equivalent circuit, `Jr`), `pmsm` (SM_PermanentMagnet without damper cage: `VsOpenCircuit`, `Lmd`, `Lmq`; needs a drive), `pmsm_damper` (with damper cage: `Lrsigmad`, `Rrd`, ...: can start on a grid). Ports `plug` (supply), `flange`, `starpoint` (Y), and heat ports when connected (`heatPort` takes every loss, or the eight separate ports). Losses as for `dc_machine` (`PRef_friction`, `PRef_statorCore` + `VRef_statorCore`, `PRef_strayLoad` + `IRef_strayLoad`, `PRef_pm` + `IRef_pm`; structural). Outputs `wMechanical`, `tauElectrical`, `tauShaft`, `is[1..3]`, `vs[1..3]`, `ir[1..2]` (cage or damper), the power balance. Supplies: `three_phase_grid` (`V_rms`, `f`), `vf_inverter` (input `f` in Hz; `VNominal`, `fNominal`), `pmsm_current_drive` (inputs `id`, `iq` in A RMS, its `flange` on the motor shaft: ideal field-oriented current control; ground the motor's `starpoint`). The reference covers them (V3.3); their energy balance counts the rotor's kinetic energy, the stray, airgap and magnet terms and `lossPowerTotal`.
- **Quasi-static machines** (`Modelica.Magnetic.QuasiStatic.FundamentalWave`, `Modelica.Electrical.QuasiStatic`: complex RMS phasors, no electrical transients, typically 10x faster): `qs_induction_machine`, `qs_pmsm`, `qs_pmsm_damper` (the same parameters as the transient machines, without `Lszero`; terminal `Y` grounds the star point inside, `D`), on `qs_grid` (`V_rms`, `f`, `phase`), `qs_vf_inverter` (input `f`) or `qs_pmsm_current_drive` (inputs `id`, `iq`; 1 MOhm across its source, as MSL's example). Their ports are of type `qs_plug`: they join only quasi-static parts (`qs_ac_voltage`, `qs_star`, `qs_ground`, `qs_current_rms`, `qs_voltage_rms`, `qs_power`), never transient plugs; shafts, heat ports and signals are shared. Each quasi-static circuit needs a `qs_ground` and exactly one source (it sets the frequency and the reference angle, `gamma0` at the start). Outputs `wMechanical`, `tauElectrical`, `abs_is[k]`, `abs_vs[k]` (RMS), `Ps_total`, `Qs_total`, the power balance. The energy balance is not covered for a QS synchronous machine on a voltage supply: the phasor model does not conserve energy while its rotor slips.
- **Coolant loops** (`Modelica.Thermal.FluidHeatFlow`, incompressible media with constant properties): `pipe` (friction through the nominal point `V_flowNominal`, `dpNominal`: linear up to `V_flowLaminar`, then quadratic, or `friction: "linear"`; height `h_g`; `m` kg of medium inside for the temperature lag; a `heatPort` that exists when connected), `valve` (opening input `y`), `volume_flow` / `pressure_increase` (and `signal_` forms), `ideal_pump` (driven by its flange), `ambient` (open ends), `pressure_reference` (closed loops), sensors for temperature, pressure and volume flow. One medium per loop: `water` (MSL's, 30 °C), `water_10degC`, `water_90degC`, `air_30degC`, `air_70degC`, `glycol20_20degC`, `glycol50_20degC`, `mineral_oil`, or `{rho, cp, cv, lambda, nu}`. Validation checks the medium and the pressure reference of every loop. A component's `T` is its outlet temperature; junctions mix.
- **DC machine** (`dc_machine`, MSL `DC_PermanentMagnet`): nominal data (`VaNominal`, `IaNominal`, `wNominal`, `Ra`, `La`, `Jr`; k = (VaNominal − Ra·IaNominal − brush drop)/wNominal), losses (`PRef_friction` with `power_w_friction`, `PRef_core`, `PRef_strayLoad`, `V_brush`; 0 unless given; references default to the nominal point), outputs `va`, `ia`, `wMechanical`, `tauElectrical`, `tauShaft`, `Ta`, `Ra_actual` and the power balance (`powerArmature`, `powerMechanical`, `lossPowerTotal`, `lossPower<Armature|Core|StrayLoad|Friction|Brush>`). Heat: no heat port (the armature at `TaOperational`), `heatPort` (every loss into one thermal node), or all six (`heatPortArmature`, `…Core`, `…StrayLoad`, `…Friction`, `…Brush`, `…PermanentMagnet`); with heat ports `Ra` follows the armature temperature (`alpha20a`).
- **Heat ports** (conditional ports): a pipe's, resistor's, ideal diode's or damper's `heatPort`, `dc_motor`'s `heatPort` (Ra and friction; or `heatPort_R`, `heatPort_friction`) and `dc_machine`'s exist when connected (`useHeatPort` / `useThermalPort = true`: a different build): the losses then heat the thermal network instead of leaving the model, and a resistor's `R_actual = R (1 + alpha (T − T_ref))` follows the port's temperature (without a heat port, at `T`, default `T_ref`). The energy balance moves those losses into the thermal storage; the reference covers one-way heating (alpha = 0): the electrical or mechanical part first, then the thermal part with its losses as sources.
- **Units:** SI. A value may also be `"10 mH"`, `"80 degC"`, `"3000 rpm"`, or `{"value": 1.85, "unit": "N/mm", "from": "feat", "what": "tip stiffness"}` for chained values; every conversion is recorded. Hz and rad/s are never converted into each other. Signal values (step heights, limits) take any unit.
- **Connections:** physical ports of the same type (pin, translational flange, rotational flange, heat port, fluid port); a signal output to inputs. A component with one port of the right type may be named alone.
- **Initial values** (`v0`, `i0`, `s0`, `v0`, `phi0`, `w0`, `T0`) default to 0 (T0 to 293.15 K). Only the free ones become `fixed=true`: a capacitor across a source or an inertia rigidly joined to another follows the others, and giving it a value is an error. Blocks start from `y_start` with their states at 0 (`initType = InitialState`).
- **Analyses:** `transient`, `steady`, `linearize` (A, B, C, D, eigenvalues, modes, Bode); `sweep` on any of them; `derived` quantities: `step` (rise, overshoot, settling), `crossing`, `window`, `steady`; `converge`; `expect`; `run`; `images`.
- **Escape hatch:** `"modelica": {"text": ..., "model": ...}`, checked but without catalog checks or reference.

### Values from the other translators (`chains.py`)

A value from another tool goes into the study as `{"value", "unit", "from", "what"}`; the result's `inputs` records the conversion. Helpers: `feat_stiffness(static, face, comp, force)` (|F| / |faces.<face>.mean_u.<c>|, N/mm), `feat_mass(result, factor)` (mass_kg; 33/140 for a cantilever's tip mass by Rayleigh), `feat_frequency(modal, i)`, `feat_conductance(thermal, face, ΔT)` (W/K), `b3dt_mass(goal, density)` (volume from build123d-translator's check × density), `b3dt_inertia(goal, density, axis, point)` (moment of inertia about an axis, kg·m², from the check's `center_of_mass` and `inertia_mm5`, parallel axes), `rayleigh_cantilever_hz(k, m)`. Keys read: fea-translator `faces.<face>.mean_u.<ux|uy|uz>`, `applied_force`, `frequencies`, `mass_kg`, `heat_flow.<face>`; build123d-translator `check()[name].volume`. cfd-translator's pressure-drop and pump curves enter as `table` blocks until fluid networks (v2).

### Interface (read by other tools; kept stable)

`outputs.<name>.{final, min, max, initial, t_min, t_max}`, `derived.<name>.*`, `steady.<name>.*`, `linearization.{eigenvalues, modes, dc_gain, bode}`, `sweep.table`.

`validate_studies` → `studies.<name>.estimate: {minutes, procs, mem_mb}` for each valid study: what its run would ask for (the same sizing as a SLURM job; minutes an upper bound), read by llm-translators' router to place runs.

## The checker

- **Validation** before anything runs: kinds, parameters and ranges, units, ports and connector types, a ground in every circuit, a reference or inertia in every mechanical system, a capacitor or a temperature boundary in every thermal network, every signal input driven once, outputs, analysis, sweep (only values that can be overridden), `expect`, `run` within the machine's caps; then the reference system finds singular models and initial values that are not free.
- **Reference implementation** (`ref.py`), independent of the generated Modelica: it writes the MSL equations of each kind into a descriptor system A z + B ż + G F(t) = 0, reduces its index (shuffle algorithm), and integrates the consistent states between the sources' breakpoints (Radau, rtol 1e-10). It gives trajectories, steady states, eigenvalues and frequency responses of linear networks (R, L, C, transformers, op-amps, sources, sensors, masses, springs, dampers, inertias, gears, the DC motor and the MSL DC machine with linear losses, thermal capacitors, conductors and convection, linear blocks and PI/PID), and it chooses which initial values are fixed in the model. Since v2 it also covers: **piecewise-linear elements by events** (ideal diode, limiter, dead zone, LimPID with its anti-windup, slew-rate limiter, the DC machine's brush drop: one linear system per set of modes, built when first needed; solve_ivp stops where a guard crosses zero, the element switches, the storage values carry over; at the start and after each switch the modes are made consistent like an event iteration; steady states pick the modes whose guards hold; no linearisation), **coolant loops** (the hydraulics by Newton, then the temperatures), and **one-way heating** (losses into a thermal network as sources from a first run). **Nonlinear terms** (on by default since 2026.10.21.24; `OMCT_REF_NONLINEAR=0` switches them off): the induction machine, the PMSM with and without damper cage (losses, temperature-dependent resistances, heat), the V/f controller, the dq transform and the speed-dependent loads, written as their equations; the nonlinear terms become inputs of the exact linear reduction, so the system is an ODE in its coordinates (solve_ivp Radau, rtol 1e-8), the terms solved in dependency order at each evaluation and their derivatives, where the dynamics need them, solved together with the state derivative; terms that need a derivative but drive nothing (a current-fed machine's voltages) are computed at the output points; a PMSM is written for a voltage or a current feed, whichever gives that ODE; otherwise a Radau IIA DAE integrator (`refnl.py`). Switched off, machines and quadratic loads are not covered. Not covered: radiation, products and divisions, two-way electro-thermal coupling (alpha ≠ 0 with a heat port), signal-driven or machine-driven pumps. Tested against closed forms: RC (1e-9), RLC step and poles (1e-8, 1e-10), mass–spring–damper (1e-10), thermal RC (1e-7), DC motor speed and poles, PI on a first-order plant, two-mass eigenvalues and frequency response, index-2 networks.
- **On every run:** balance (omc's equation and variable counts; omc itself accepts an unbalanced model), initialisation (homotopy noted), the solver (assertions, exit code, statistics), every value refused or unknown to the compiled model (OpenModelica only warns and runs on), every applied value read back from the result file, events (chattering), finite outputs, and:
  - **the energy balance:** work in at the boundaries (sources −∫v·i dt, force and torque sources ∫f ds and ∫τ dφ, temperature and heat-flow boundaries −∫Q dt, op-amp supplies) = change of stored energy (½Cv², ½Li², ½mv², ½Jω², ½c·Δs², C·T) + dissipation (LossPower, lossPower), trapezoids on the output grid, judged at max(1 %, 3 × the Richardson estimate of the integration error);
  - **the reference comparison** (linear, piecewise-linear and coolant networks, AC machines, speed-dependent loads): the reference implementation on the same time points (events and source steps left out), max error / range ≤ max(1e-4, 100 × tolerance); for `linearize`, eigenvalues within 1e-5 of the largest;
  - **Independent checks:** catalog studies are compared with the reference implementation; custom models (`modelica`) with a second run by the other integrator (`checks.cross_solver`, numerical errors only). A failure of that check alone is retried once at tolerance/100: integration error closes the gap, a model difference does not. `invariants: [{signal, kind: zero | constant, abs | rel}]` checks what the model must keep (a balance error at 0, a total constant).
  - **`converge: true`:** a second run at tolerance / 10; outputs change by ≤ max(1e-4, 100 × tolerance) of their range (more for outputs with a large offset). Outputs that are constant by design (balance totals, energy errors) vary only by solver noise, which shrinks with the tolerance: they are listed in `checks.converge.not_judged` instead of failing. `converge: {abs_tol: {output: value}}` judges those outputs by their absolute change instead (values with units, e.g. `"1 mJ"`).
  `reliable` is false when any check fails (`unreliable_because` lists them); `expect` sets `passed`, not `reliable`.

### Benchmarks (`omct bench`)

| Case | Closed form | Tolerance |
|---|---|---|
| `rc_step` | v(τ) = 1 − 1/e at τ = RC; v(5τ) | 1e-4 |
| `rlc_step` | overshoot exp(−πζ/√(1−ζ²)) (ζ = 0.5), peak at π/ω_d | 2e-3 (grid) |
| `rlc_poles_bode` | f_n = 1/(2π√LC), ζ = R/2·√(C/L), \|H\| at f_n and 1 kHz | 1e-5; 1e-3 dB |
| `msd_modes` | ω_n = √(c/m), ζ = d/(2√(cm)), static compliance 1/c | 1e-5 |
| `msd_free` | first zero of the free vibration | 1e-4 |
| `inertia_torque_step` | ω = τ(t − t0)/J, φ = τ(t − t0)²/(2J) | 1e-6 |
| `dc_motor_steady` | ω = kV/(k² + Rd), i = dω/k | 1e-5 |
| `thermal_rc` | time to 80 °C, T(t) | 1e-4, 1e-6 |
| `thermal_steady` | T∞ = T_a + Q/G (steady analysis) | 1e-7 |
| `two_mass` | ω² = c(J1 + J2)/(J1 J2) | 1e-5 |
| `pi_first_order` | PI on a first-order plant: overshoot and peak time (scipy.signal) | 2e-3 |
| `sweep_rc` | τ = RC at R = 500, 1000, 2000 Ω; one build for the three points; all reliable | 1e-4 |
| `chain_feat_modal` (by name) | fea-translator's static cantilever (k = F/u) and mass → Rayleigh √(k/(33/140 m)) = 1.0146 × fea-translator's modal first frequency | 1 % |
| `chain_b3dt_mass` (by name) | build123d-translator box volume × density → mass; f = √(k/m)/2π | 1e-5 |
| `coolant_open_step` | water through a pipe heated with 2 kW (FluidHeatFlow): outlet T a first-order lag, τ = m c_v/(ṁ c_p) = 5.02 s; T(40 s); the friction curve | 1e-4, 1e-6, 1e-9 |
| `coolant_loop_steady` | closed loop: pump, heater 1 kW, cooler 200 W/K to 20 °C: T_cool = T_amb + Q/G, T_hot = T_cool + Q/(ṁ c_p) | 1e-7 |
| `coolant_hydraulics` | pressure source, quadratic pipe and half-open valve: the operating point solves a quadratic in V | 1e-7 |
| `dc_machine_nominal` | MSL DC_PermanentMagnet with its example data at 100 V: no-load speed Va/k, then wNominal and IaNominal at nominal load; Ra·Ia² | 1e-4, 1e-5 |
| `dc_machine_losses` | the same with linear friction (100 W) and core losses (50 W): the steady state of the linear equations (speed, current, losses, torque) | 1e-5 |
| `resistor_self_heating` | 10 Ω on 10 V heating 100 J/K through its heatPort, 0.5 W/K to 20 °C: τ = C/G = 200 s, T(1000 s) | 1e-4, 1e-5 |
| `damper_heating` | a flywheel spinning down through a rotational damper whose heatPort feeds 1 kJ/K: the kinetic energy lost as heat; w0·e^(−dt/J) | 1e-5, 1e-4 |
| `dc_machine_heating` | the DC machine at nominal load, heatPort on 2 kJ/K cooled by 10 W/K: steady T = T_amb + Ra·Ia²/G = 70 °C (and Ta) | 1e-5 |
| `limiter_loop` | P control of a first-order plant through a limiter: saturation ends at t = 0.1 − ln(1 − 6/20), then the linear loop | 1e-4, 1e-5 |
| `rectifier_mean` | half-wave rectifier (IdealDiode, Vknee 0.7 V) into 100 Ω: the mean current over a period from MSL's characteristic, the peak | 1e-3, 1e-4 |
| `slew_rate_ramp` | a unit step through a slew-rate limiter (2/s, Td 1 ms): the ramp, then the exponential | 1e-4, 1e-6 |
| `dc_machine_brush` | the DC machine with a 2 V brush drop at nominal load: steady ia = TL/k, w = (Va − V_brush − Ra ia)/k | 1e-5 |
| `three_phase_rl` | symmetric 230 V source, star R-L load with a floating star point: quasi-RMS current, P, Q over the last period from the phasors | 1e-5 |
| `three_phase_delta` | the same source on a delta of resistors: line current 3V/R, P = 9V²/R, Q = 0 | 1e-5 |
| `im_grid_slip` | the MSL induction machine on a 100 V 50 Hz grid at 100 N.m: speed (slip) and stator current from the equivalent circuit, the torque | 1e-4, 1e-3 |
| `pmsm_current_torque` | the MSL PMSM with the ideal current drive (Id −53.5, Iq 84.6 A): torque 3/2·p·ψM·√2·Iq, the speed against a quadratic load | 1e-4 |
| `im_vf_start` | the induction machine started by a V/f inverter (0 → 50 Hz in 1 s), 100 N.m: the grid's steady speed | 1e-4 |
| `pmsm_damper_grid` | the PMSM with damper cage on a 112.3 V 50 Hz grid, started synchronous, 50 N.m from 0.2 s: it stays synchronous, torque = load | 1e-6, 1e-4 |
| `quadratic_load` | an inertia driven by 10 N.m against a quadratic speed load: w = √50·tanh(t√2/J) (crossing time, w(2 s)) | 1e-4, 1e-6 |
| `im_grid_delta` | the induction machine in delta on 100/√3 V per phase: the star machine's speed and torque on 100 V | 1e-4, 1e-3 |
| `qs_im_grid_slip` | the QS induction machine on a QS 100 V 50 Hz grid, 100 N.m: speed, current (`qs_current_rms`) and power (`qs_power`) from the equivalent circuit | 1e-6, 1e-5 |
| `qs_pmsm_current_torque` | the QS PMSM on the QS current drive: torque 3·p·ψM·Iq from the start, so the speed against the quadratic load is w∞·tanh(t√(Tk)/J); the stator voltage from the dq phasors | 1e-7, 1e-5 |
| `qs_im_vf_start` | the QS induction machine started by the QS V/f inverter, 100 N.m: the grid's steady speed | 1e-6 |
| `qs_pmsm_damper_grid` | the QS PMSM with damper on a QS grid, started synchronous, 50 N.m: synchronous, torque = load | 1e-7, 1e-5 |
| `qs_im_grid_delta` | the QS induction machine in delta on 100/√3 V | 1e-6, 1e-5 |
| `fl_drain_torricelli` | a tank emptying through an orifice: √h falls linearly, m(0) = ρA_o√(2gh0/ζ); mass balance | 1e-4 |
| `fl_pipe_laminar` | Hagen-Poiseuille m = ρπd⁴Δp/(128μL) (Re 31) | 1e-4 |
| `fl_pump_system_curve` | a quadratic pump curve on dp = aV²: ρgH(V) = aV² | 1e-4 |
| `fl_valve_kv` | a fully open valve sized by Kv: m = 27.7e-6 Kv √(ρΔp) | 1e-6 |
| `fl_heated_pipe` | 5 mixed volumes at a wall (constant α): T_k = (ṁc_pT_(k-1) + αA_kT_w)/(ṁc_p + αA_k); Q = ṁc_pΔT | 2e-3 K, 1e-3 |
| `fl_air_fill` | adiabatic filling of a volume with air: T = T0(m0 + γṁt)/(m0 + ṁt), m = m0 + ṁt | 0.3 K, 1e-5 |
| `fl_pipe_turbulent` | a rough pipe at Re 1.9e4: Colebrook-White, explicit in Δp (λ₂ = 2ΔpD³ρ/(Lμ²)) | 1e-6 |
| `fl_two_tanks` | two open tanks joined by a pipe with Δp = k·ṁ: the levels meet with τ = k/(g(1/A₁ + 1/A₂)); mass balance | 1e-5 |
| `fl_cfdt_pump` | the cfdt chain: four cfd-translator pump results (one at 1200 rpm) give the head and power curves; the pump at 1300 rpm on dp = aV²: V, head, W = r³(500 + 10⁵V/r), η = ρgVH/W | 1e-6 |
| `fl_cfdt_resistance` | the cfdt chain: `fl_resistance` fitted to three OpenFOAM runs of a 20 mm pipe (carbonio) predicts the fourth: exact against the fitted law; cfd-translator's own flow within 0.5 % (got 0.08 %) | 1e-6; 5e-3 |
| `fl_sweep_opening` | a sweep over a valve's constant opening (a lifted value) on one build: m = opening·27.7e-6·Kv·√(ρΔp) | 1e-6 |
| `fl_fit_kv` | Kv fitted to a measured steady flow: Kv = ṁ/(27.7e-6·√(ρΔp)) | 1e-6 |
| `fl_check_valve` | check valves: a valve forward (m = 27.7e-6·Kv·√(ρΔp)) and backward (0); a pump against 25 m (above its 20 m shutoff: closed, head 25 m) and against 10 m (open: 20 − 2·10⁵V² = 10) | 1e-6 |
| `fl_tank_port_drain` | a tank draining through a port with losses (ζ_out 0.5): √h falls at A_p/(2A)·√(2g/(1.5 − (A_p/A)²)) | 1e-6 |
| `fl_loop_reference` | a closed loop: a tank with port losses (3 ports), two pumps in parallel at different speeds, a pipe and a valve; OpenModelica against the reference (OpenModelica only) | 1e-4 |
| `fl_heated_tank` | a closed tank heated at Q: T = T₀ + Qt/(ρAhc_p) (u = c_v(T − T₀), c_v = c_p); the energy balance to rounding | 1e-6 |
| `fl_pump_heating` | a pump with a volume (0.05 m³, 290 K) lifting water 10 m: W = ρgHV/η warms the flow, T = T_in + W/(ṁc_p) + (T_start − T_in − W/(ṁc_p))·e^(−ṁt/m_v), read by a sensor after it | 1e-6; 1e-5 K |
| `fl_thermal_reference` | a pump, a heated tank tied by a conductor to a capacitor with its own heater, an orifice: temperatures and heat flows against the reference (OpenModelica only) | 1e-4 |
| `fl_pump_into_tank` | a pump with a volume and a check valve straight into a tank (failed in OpenModelica before .20), against the reference (OpenModelica only) | 1e-4 |
| `fl_heated_loop` | a heated closed loop: tank, check-valve pump with a volume, valve, heated dynamic pipe (refused before .20); judged by the balances and the other integrator (OpenModelica only) | balances |
| `fl_network_reference` | a pump on a transitional pipe in parallel with an orifice and an equal-percentage valve, a generic resistance, a filling tank: no closed form, OpenModelica against the Fluid reference (OpenModelica only) | 1e-4 |
| `fit_rc_tau` | R fitted to an RC step with Gaussian noise (σ = 1e-3, seed 7, 201 points): R within 4 standard errors, the standard error against σ/‖∂v/∂R‖, reduced χ² ≈ 1 | 4 se; 5 %; 0.3 |
| `fit_rc_unidentifiable` | R and C fitted together: `identifiable` false, correlation −1 (only RC is determined) | exact; 0.02 |
| `fit_thermal_steady` | h from two steady temperatures, T∞ = T_a + Q/(hA) | 1e-5 |
| `fit_thermal_curve` | m, h and T0 from a heating curve (composite values: C = m·cp, G = h·A) | 1e-4; 1e-3 K |
| `fit_msd` | spring c and damper d from the free vibration | 1e-4, 1e-3 |
| `chain_b3dt_inertia` (by name) | two build123d-translator steel discs on a torsion spring, about the axis and about a parallel axis 30 mm off: J = m r²/2, J + m d²; f = √(c/ΣJ)/2π | 1e-5 |

A case passes when its run is ok and reliable (energy, reference) and every check holds. All pass with `--solver ref`
(the machines and the quadratic load, the nonlinear ones, need OpenModelica when `OMCT_REF_NONLINEAR=0`); with OpenModelica: see `planning.md` (State).

### Assumptions about OpenModelica

Listed in `planning.md` (A1–A19), each with the probe that checks it (`tools/m0_probe.sh`, run on mochi).

## How it works

| Module | Role |
|---|---|
| `catalog.py`, `catalog_fluid.py` | the curated MSL 4.0.0 kinds (including Modelica.Fluid media, modifiers, and `fl_*` registrations): classes, ports, parameters (SI), variables, initial values; checked against the MSL sources by `tools/check_catalog_msl.py` |
| `units.py` | values with units to SI, recorded |
| `network.py`, `network_fluid.py` | a study resolved: values, composites expanded into elements, conditional ports and port groups, ports to nodes, signal nets, ground/reference/pressure-reference, medium checks, and Modelica.Fluid circuit/loop resolution |
| `format.py` | `study_format()`, `validate()` |
| `modelica.py` | the model text (stable, sorted), its structure (values as placeholders: the build cache key), the override file, the omc script |
| `ref.py`, `ref_signals.py`, `ref_stamp.py`, `ref_machines.py`, `ref_coolant.py`, `ref_nonlinear.py`, `refqs.py`, `refnl.py`, `fluidref.py`, `fluidref_media.py`, `fluidref_thermal.py` | the reference implementation (linear networks, coolant hydraulics, one-way heating, piecewise-linear modes and events; nonlinear terms of machines and loads; quasi-static circuits and machines as (re, im) pairs) and the choice of fixed initial values; the Radau IIA DAE integrator |
| `omc.py` | the only module running omc: version, MSL, the build script and its printed values, errors mapped to declarations, the build cache (flock, atomic rename, pruned to 6 files) |
| `simrun.py` | runs a cached model: override file, flags, process group, timeout and cancel flag, `OMP_NUM_THREADS=1`; reads the log (refused overrides, assertions, chattering, statistics) and reads values back |
| `matfile.py`, `linear.py` | the MAT v4 result file; `linearized_model.mo` → A, B, C, D, modes, DC gain, Bode |
| `post.py`, `energy.py`, `bench.py`, `bench_fluid.py` | outputs, derived quantities (step, crossing, window, steady), comparisons, expect; the energy balance; the benchmarks |
| `runner.py`, `checks.py`, `fit.py`, `fit_spec.py`, `api.py`, `proc.py`, `io_util.py` | one study end to end with every check; parameter estimation; the API (pool, request folders, status from files, cancel, jobs, benchmarks); process groups |
| `render.py`, `mcp_server.py`, `sweep.py` | time and Bode plots; the MCP server; sweeps |
| `chains.py` | values from fea-translator and build123d-translator results (masses, moments of inertia about an axis), with provenance |
| `executor.py`, `runtime.py` | the local pool or one SLURM job per study: omct's sizing and estimates, run-study, and thin wrappers over llmt-runtime's SLURM layer (job.sh/job.json, states, jobs, cancel); `runtime.py` configures llmt-runtime for omct (`RT`, its hooks) |
| `cli.py` | `omct status [REQUEST] | format | validate | model | run | bench | jobs | cancel | images | run-study` |

### Sweeps

`"sweep": {"params": {"pi.k": [0.5, 1, 2], "pi.T": [0.1, 0.2]}, "mode": "grid" | "zip", "report": ["derived.y.overshoot_pct"]}` on any analysis. Each point is the study with those values (parameters or initial values, with units allowed), run in `points/pNNNN/` with every check; the first point builds the model, the others reuse it and run `run.procs` (or `OMCT_PROCS`) at a time, in processes (in threads inside the server's daemonic pool). Values compiled into the model (see the run warnings) make variant builds. Result: `sweep.table[i] = {point, params, params_si, values, ok, reliable, why}`, `columns`, `builds`, `ok_points`, `reliable_points`, `failed`; with `images`, `images/sweep.png` (each column against the first parameter). Default report: `outputs.*.final` (`steady.*.value`; `linearization.natural_frequencies_Hz`, `damping_ratios`, `time_constants_s`) and every numeric derived quantity.

### Parameter estimation (`fit`)

`"fit": {"params": {"R.R": {"initial": "3 kOhm", "min": 100, "max": 1e5}}, "data": {"v": {"t": [...], "y": [...], "unit": "mV", "sigma": 2}}}` adjusts run-time values (catalog parameters that are not structural, initial values `v0`, `T0`, ...; for custom models, Modelica paths) to measured data:

- `data`: per study output, a time series inline (`t`, `y`, at most 5000 points) or from a CSV on the machine (`csv`, `t` and `y` column names; with a CSV, choose the machine with `run.host`); `unit`, `t_unit`, `sigma` (in the data's unit), `weight`. Without `sigma` each output is scaled by its range, so outputs weigh alike.
- `steady`: operating points `[{"set": {"q.Q_flow": 50}, "values": {"T": "120 degC"}, "sigma": ...}]`; each runs to the end of the analysis and must have settled.
- `starts` (1): more starts spread over the bounds (Sobol, fixed seed), the best kept; `max_evaluations` (400): model runs per fit, Jacobian runs included.
- Not with `sweep` or `converge`. `run.timeout_s` limits the whole fit: when it runs out, the fit ends at its last accepted point (`status` `time_limit`, unreliable; `extend(request, hours)` adds time while it runs); `validate_studies` warns when the expected time is longer. A fit's SLURM job asks for min(`run.procs`, parameters) CPUs.

How it runs: scipy's bounded least squares (trf; log scale for parameters with min > 0). OpenModelica: one build, then one run per evaluation by override file at the study's tolerance / 10, recording only the outputs, without checks; the Jacobian's runs `run.procs` at a time. `solver: "ref"` fits catalog studies with the reference solver (steady points exact). At the best values one full run with every check gives the study's outputs and checks.

Result `fit`: `params.<p>` (`value`, `stderr`, `ci95`, `at_bound`, `separable`, `initial`, `min`, `max`, `scale`), `correlation`, `identifiable` (false when two parameters correlate above 0.98, a parameter is not constrained, or the problem is near singular: `not_separable` names the pairs, `not_constrained` the parameters whose 95 % interval is wider than min..max; their `constrained` is false and an open interval end is null), `chi2_reduced` (with σ: about 1 when the model fits within the noise), `quality` (per output `rms`, `r2`, `max_abs`; per steady point model against data), `residuals` (t, data, model), `starts`, `status` (converged / max_evaluations / time_limit / failed), `evaluations`, `runs`, `seconds`. Standard errors: (JᵀJ)⁻¹ of the χ residuals with σ, else scaled by the residual variance; log parameters by the delta method. `images: true` adds `fit_<output>.png` (data, the fitted model, residuals) and `fit_steady.png`. Progress (`study_status`): start, model runs, best cost.

### Modelica.Fluid (`fl_*` kinds)

Real media, pipes sized by geometry, valves, pumps on head curves and tanks, next to the simpler FluidHeatFlow coolant kinds (the two never connect). `study_format(topic="fluid")` lists the kinds, media and conventions. A circuit's medium is given on one component (default water); it needs an `fl_boundary` or an `fl_tank` (a gas: also an `fl_volume`). Ports of `fl_boundary`, `fl_mass_flow`, `fl_tank` and `fl_volume` take any number of connections. omct adds `inner Modelica.Fluid.System system` (initial balances fixed: storages start at `T_start`, `p_start`, `level_start`); an `fl_system` component named `system` changes it. Speeds are rad/s (`"1450 rpm"` accepted); the generator converts them for MSL's pumps (a Gain for the `w_in` input). Pump curves, flow-model and heat-transfer data and a valve's constant opening become top-level parameters `omct_<component>_<name>`, so sweeps and fits change them without a rebuild (a DynamicPipe's length and height_ab are fixed by OpenModelica: structural). Volumes of a constant-density liquid (`fl_volume`, `fl_dynamic_pipe`, pump volumes) get `preferredMediumStates=false`: with MSL's preference for p as a state OpenModelica 1.27.2 failed on closed loops and on a pump volume before a tank (planning.md V5 FL10); without it closed liquid loops may hold volumes and heated dynamic pipes (a dynamic pipe right after a pump keeps modelStructure av_b). Fluid studies get a mass balance (`checks.mass`) and an energy balance (`checks.fluid_energy`: the change of the internal energy stored in tanks, volumes, pump volumes and dynamic pipes against the enthalpy the boundaries and sources put in plus every storage's heat and work, Qb_flow and Wb_flow, so heat ports and pump power; trapezoid with its Richardson error, relative to the energy throughput, within max(1e-5, 100 × tolerance); vessels' kinetic energy at their ports counted as MSL does), and those outside the reference the cross-solver run (`checks.cross_solver`; `cross_check: true` asks for it on any Fluid study, false skips it). The reference implementation (`fluidref.py`, ported from the MSL 4.0.0 sources: detailed wall friction with its regularisation, orifice, generic resistance, valves, pump curves with the affinity laws, open tanks) covers constant-density liquids (water, custom liquids) built from boundaries, mass-flow sources, `fl_pipe`, `fl_resistance`, `fl_orifice`, `fl_valve`, `fl_valve_linear`, `fl_pump`, `fl_tank` and the sensors, with constant values; temperatures are not compared (`checks.reference.not_compared`). It also runs such studies alone (`solver: "ref"`). Check valves (valve and pump) and tank port losses (`port_diameter`) are covered too. **Temperatures** (FL9): the reference also computes the fluid's temperatures for constant-property liquids: ideal mixing at connection points, isenthalpic static parts, a pump without a volume heating the flow by W/ṁ, tanks and pump volumes as energy storages (u = c_v(T − T₀), h = c_p(T − T₀), the kinetic energy at lossy tank ports), and a linear thermal network on the tanks' heat ports (`fixed_temperature`, `fixed_heat_flow`, `thermal_conductor`, `thermal_resistor`, `heat_capacitor`, `temperature_sensor`); a `T_in` input switches the temperatures off (the outputs that need them are then `not_compared`). Not covered (the reason is in the warnings): dynamic pipes and volumes, gases and T-dependent liquids, pump shafts, inputs that change the flows (p_in, m_flow_in, opening, w_in), studies mixing Fluid with other domains. A pump with `checkValve` needs a volume `V > 0` (closed, a pump without one has no equation for its enthalpy and OpenModelica stops); a pump volume gets the system's energy dynamics and a start flow. Outputs of ports that take several connections: `tank.port[k].p`, or `tank.port.m_flow` (the sum over the connections). `fl_resistance` needs a > 0 (MSL 4.0.0 gives ṁ = ρbΔp for a = 0). **From cfd-translator** (the `cfdt` key, FL5): `"pump": {"kind": "fl_pump", "cfdt": [<cfd-translator pump study results>]}` sets `curve`, `N_nominal`, `power` and `rho_power` (points at other speeds moved by the affinity laws; head and shaft power by least squares, a quadratic from three or more flows); `"r": {"kind": "fl_resistance", "cfdt": [<results>] or {"results": [...], "mu": Pa·s}}` fits a, b of Δp = aV|V| + bV to the total pressure drops (non-negative least squares), then scales a by the circuit's density over cfd-translator's (and b by the viscosities when `mu` is given). Values given in the study win; unreliable results are refused; `inputs.<comp>.cfdt` lists the points, the fits and the scaling. A pump's `power` curve (also given directly) uses MSL's quadraticPower with `rho_nominal` = `rho_power`: η = ΔpV/W. **Sweeps and fits** over Fluid values run on one build: every value that is not structural changes at run time, including the lifted ones (pump curve points, a valve's constant opening and rangeability) and Kv/Cv/Av, pipe length and roughness, pump speeds (checked on carbonio: a six-parameter sweep matched the reference to 5e-16, a fit of Kv from a measured flow to 1.5e-11). Structural (a rebuild): the medium, `friction`, a valve's `characteristic`, a dynamic pipe's `length`, `height_ab` and `nNodes`, a pump's `nParallel`, `V`, `checkValve` and `rho_power`.

## For LLM tools: the MCP server

`omct-mcp` (stdio; `--http 8770` for HTTP). Tools: `study_format`, `validate_studies`, `run_studies`, `study_status`, `get_model`, `run_benchmarks`, `bench_status`, `jobs`, `cancel`, `get_image` (a PNG as an MCP image: the model sees it, the user usually does not, so the instructions tell the model to chart `outputs.<name>.series` itself for the user), `render_images`, `get_file`. `run_studies` and `study_status` return within 50 s with the rest `pending` (stage, elapsed, the time limit left); studies run in a worker pool (`OMCT_WORKERS`, 2) that lives across calls, and every state is read from the request folder, so another server process sees the results. Polling costs tokens: the instructions tell the model to report when a long run should finish and stop. `tools/mcp_smoke.py` runs the server as the Claude app would and simulates one example.

The server's common code is llmt-runtime's (`llmt_runtime.server.Server`, `mcp_server.GUARD`; from 2026.11.09.3):

- **Calls:** every tool runs in a worker thread under a 48 s deadline (SLURM commands and `study_status`'s wait keep to it, the wait ending 3 s before it), so each answers within its `wait_s` (≤ 50 s). A crash comes back as an error with its text and the log that holds the traceback.
- **Log:** `$OMCT_OUT/.server/<time>_<host>_<pid>.log` (the newest 20 kept): start (omct and llmt-runtime versions), each call (`call`, `done` with its duration, `FAIL` with the traceback, `refused`), signals, fatal errors (faulthandler), uncaught exceptions, exit.
- **Stale servers** (llm-translators docs/SHARED.md): when a newer release is installed (shared install: `<prefix>/current` moved; checkout: omct's or llmt-runtime's `__init__.py` has another version), a call that finds the server idle is refused with `STALE_SERVER` (the router repeats it on a new server) and the server exits; an idle stale server exits by itself within about two periods (`OMCT_STALE_CHECK_S`, 10 s); a busy one answers with a `server_stale` note and exits once idle. The exit stops the study pool for at most 10 s, then exits anyway. `OMCT_EXIT_WHEN_STALE`: 1 always, 0 never; default: shared installs. Only a server started by `omct-mcp` refuses or exits (never tests or `run-study`).
- **Signals:** SIGTERM/SIGHUP/SIGINT (`llmt servers --stop`) stop the study pool first (at most 10 s), then end the server.

Pictures: `"images": true` in a study writes `images/outputs.png` (one panel per unit) or `images/bode.png` (linearize with `bode`); `render_images` draws other selections (`{name, outputs, window}`) from the saved `series.npz`.

## Files

`examples/studies.json` (the typical requests: DC motor with PI speed control, heated aluminium block, RLC filter Bode and square wave, two-mass drive, PI gain sweep, a chained bracket, and a DC machine cooled by a water loop: `motor_cooling`), `tests/`, `tools/m0_probe.sh` and `tools/v2_probe.sh` (OpenModelica probes).

## Versions

See [CHANGELOG.md](CHANGELOG.md) for the full release history. The package version is defined once in `openmodelica_translator/__init__.py` (`pyproject.toml` reads it dynamically).

Author: Nicola Ferralis <feranick@hotmail.com>.
