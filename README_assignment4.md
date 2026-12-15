# Exercise 4 Submission — RoboCup SSL Strategy

## Project Additions

* **`helpers/state_filter.py`**: State estimation and filtering module using a Kalman filter.
* **`strategies/interceptor_tools`**: Motion and geometry helper functions for the interceptor.

---

### Start grSim and run the evaluation

The code can be run as orginally intended

Start grSim in Docker and wait until the grSim window is shown at
http://localhost:6080 

On Linux, Windows and Macs with an Intel processor:

```sh
docker run --rm -p 6080:6080 -p 20011:20011/udp --add-host=host.docker.internal:host-gateway alibmj/ssl_lab
```

On Macs with Apple silicon (M1, M2, M3, M4, ...):

```sh
docker run --rm --platform linux/amd64 -p 6080:6080 -p 20011:20011/udp alibmj/ssl_lab
```

On Apple silicon the image runs under emulation, so
grSim may run slower; the evaluation still covers 60 simulated seconds but can take longer in real time.

grSim must use the Division B field (9 x 6 m) and at least 2 robots per team. Then, in
another terminal with `grsim_venv` active, run the evaluation:

```sh
python -m ssl_strategy_api.run_demos.run_grsim_exercise4
```