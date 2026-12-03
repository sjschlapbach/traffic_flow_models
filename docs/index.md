# traffic-flow-models

A modular Python library for macroscopic traffic flow simulation on highway networks. It implements both the **Cell Transmission Model (CTM)** and the **METANET** model on a unified network representation, with consistent interfaces for demand definition, ramp metering control, and result visualisation.

The library can be installed from [PyPI](https://pypi.org/project/traffic-flow-models/) through the following command, while the source code is available on [GitHub](https://github.com/sjschlapbach/traffic_flow_models):

```bash
pip install traffic-flow-models
```

---

## Why macroscopic models?

Microscopic simulators track individual vehicles and capture detailed dynamics, but their computational cost scales with vehicle count, making them impractical for large networks, long time horizons, or real-time optimisation. Macroscopic models aggregate traffic into three continuum variables — **flow** \(q\) (veh/h), **density** \(\rho\) (veh/km/lane), and **mean speed** \(v\) (km/h) — and operate orders of magnitude faster while remaining mostly compatible with loop-detector measurements.

---

## What this library provides

**Traffic flow models**

- **CTM** — First-order model based on the LWR theory and a triangular fundamental diagram.
- **METANET** — Second-order model with an explicit speed dynamics equation, capturing driver anticipation, speed relaxation, and merging effects.

Both models operate on an identical network representation and use consistent input interfaces, making their outputs directly comparable under the same conditions.

**Simulation infrastructure**

- `Network`, `Node`, `MotorwayLink`, `Onramp`, `Offramp`, `Origin`, `Destination`
- `Simulation` — time-stepping, metrics computation, result save/load, visualisation

**Ramp metering control**

- `AlineaController` — local I-type feedback (ALINEA)
- `MetalineController` — coordinated multi-ramp feedback (METALINE)
- `FlowController` — fixed-rate metering
- `CustomController` — base class for user-defined strategies

**Experimental components**

- `Calibrator` — sliding-window least-squares parameter estimation

---

## Quickstart

```python
from traffic_flow_models import (
    Network, Node, MotorwayLink, Origin, Destination,
    CTM, Simulation,
)

# 1. Build a minimal single-link network
origin = Origin(id="o_main")
dest   = Destination(id="d_main")
link   = MotorwayLink(id="m1", length=4.0, lanes=2,
                      lane_capacity=2000, free_flow_speed=100, jam_density=180)
n_in   = Node(id="n_in",  incoming=[origin], outgoing=[link])
n_out  = Node(id="n_out", incoming=[link],   outgoing=[dest])
net    = Network(nodes=[n_in, n_out])

# 2. Run a CTM simulation (1-hour, 10-second steps)
sim = Simulation(network=net, model=CTM())
time_arr, states, disturbances = sim.run(
    duration=1.0,
    dt=10 / 3600,
    origin_demands={"o_main": lambda t: 1500.0},
    turning_rates={
        "n_in":  lambda t: {"m1":     1.0},
        "n_out": lambda t: {"d_main": 1.0},
    },
    destination_flow_bc={"d_main": lambda t: 2000.0},
    destination_density_bc={"d_main": lambda t: 0.0},
    plot_results=False,
)
```

See the [Quickstart guide](getting-started/quickstart.md) for a complete worked example.

---

## Citation

Whenever you use this library in scientific work, please cite the accompanying paper. It also describes the framework in detail and contains further results, such as model comparisons, ramp-metering case studies and calibration experiments.

> Schlapbach, J., Makridis, M. A., & Kouvelas, A. (2026). Unified open-source framework for macroscopic traffic flow modelling on highway networks. In _26th Swiss Transport Research Conference (STRC 2026)_. ETH Zurich. [https://doi.org/10.3929/ethz-c-000810388](https://doi.org/10.3929/ethz-c-000810388)

```bibtex
@inproceedings{schlapbach2026unified,
  author    = {Schlapbach, Julius and Makridis, Michail A. and Kouvelas, Anastasios},
  title     = {Unified Open-Source Framework for Macroscopic Traffic Flow Modelling on Highway Networks},
  booktitle = {26th Swiss Transport Research Conference (STRC 2026)},
  address   = {Ascona, Switzerland},
  month     = May,
  year      = {2026},
  publisher = {ETH Zurich},
  doi       = {10.3929/ethz-c-000810388},
  url       = {https://doi.org/10.3929/ethz-c-000810388},
  copyright = {Creative Commons Attribution 4.0 International}
}
```

---

## Licence

[MIT](https://github.com/sjschlapbach/traffic_flow_models/blob/master/LICENSE) · Authors: Julius Schlapbach, Krishna Kanth Vuppala Narasimha, Anastasios Kouvelas, Michail A. Makridis (IVT, ETH Zurich)
