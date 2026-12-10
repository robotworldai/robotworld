# Agent-runtime image design

A runtime image should build from the pinned `codex/` source or include a locally built binary whose provenance has been checked. Record the dependency lock, binary hash, and source commit. Installing a different CLI through npm or pip is not an equivalent evaluation runtime.

Inject configuration and credentials at runtime. Images must not include personal authentication or global installation files. The benchmark coordinator communicates through the standard app-server protocol.

## Agent sandbox Python dependencies

During shell-enabled episodes, agents routinely write Python scripts in `/workspace` to inspect `/observations` images, run geometry/kinematics checks, or fit trajectories. Keep the agent sandbox's Python environment explicit rather than relying on whatever happens to be installed on the host:

| Module | `pip` package (`requirements-agent.txt`) | Debian/Ubuntu `apt` package |
| --- | --- | --- |
| `numpy` | `numpy>=1.26` | `python3-numpy` |
| `PIL` | `pillow>=10` | `python3-pil` |
| `cv2` | `opencv-python-headless>=4.8` | `python3-opencv` |
| `scipy` | `scipy>=1.11` | `python3-scipy` |
| `matplotlib` | `matplotlib>=3.8` | `python3-matplotlib` |
| `imageio` | `imageio>=2.31` | `python3-imageio` |

- **Harbor task containers (`tasks/*/environment/Dockerfile`)**: all 84 packaged Harbor task Dockerfiles install this same package set alongside `mcp==1.30.0`.
- **Docker agent backend (`WORLD_AGENT_BACKEND=docker`)**: bake `environment/containers/runtime/requirements-agent.txt` (or `pip install '.[agent]'`) into the pinned agent runtime image (`WORLD_AGENT_DOCKER_IMAGE`).
- **Bubblewrap agent backend (default, `WORLD_AGENT_BACKEND=bubblewrap`)**: `IsolatedCodex` starts `bwrap` with `--clearenv`, `PATH=/usr/bin:/bin`, and read-only mounts of `/usr/bin` and `/usr/lib` only (neither `.venv` nor `/usr/local` is mounted). Install the system `apt` packages above so `/usr/bin/python3` inside the sandbox can import them, and verify with:

```bash
python3 -m environment.runtime.isolated_codex --check-sandbox-deps
```

Set `WORLD_AGENT_REQUIRE_PYTHON_DEPS=1` to fail fast during `IsolatedCodex` startup if any of these modules are missing from the bubblewrap sandbox (by default a `RuntimeWarning` is emitted).
