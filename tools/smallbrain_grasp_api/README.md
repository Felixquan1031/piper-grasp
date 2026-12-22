# Smallbrain PiPER grasp API

This adapter publishes two fixed Tool contracts and submits them to the existing
authenticated PiPER runner. It does not import or modify grasp algorithms, and
`GET` discovery never starts a robot action.

## Endpoints

| Method | Path | Meaning |
|---|---|---|
| GET | `/tools` | The two discovery objects, in `{ "tools": [...] }` |
| GET | `/tools/smallbrain.grasp_bottle` | Bottle discovery object |
| GET | `/tools/smallbrain.grasp_bag` | Bag discovery object |
| POST | `/api/tools/smallbrain.grasp_bottle` | Submit fixed `grasp_bottle` action |
| POST | `/api/tools/smallbrain.grasp_bag` | Submit fixed `grasp_bag` action |

The business `input_schema` is an empty object: Agent supplies no parameters.
SmallbrainToolkit injects `invocation_id` into the flat POST body, so the Tool
API receives exactly `{ "invocation_id": "sbi_example_001" }`. On acceptance,
the response echoes that ID and returns `status: running`. The business
`output_schema` excludes `invocation_id`, because SmallbrainToolkit removes it
before validating the response.
`running` reports submission only. Runner errors return `status: failed` with
`error.code` and `error.message`. Invalid JSON or input gets HTTP 400, and a
missing or incorrect bearer token gets HTTP 401. The adapter derives a stable
runner UUID from the platform `invocation_id`; retry with the same invocation
ID to use the runner's authoritative idempotency journal.

The adapter always sends `headless=true`, `speed_percent=18`, and
`planning_timeout_s=120`. It accepts no arbitrary command, path, or motion
arguments. The existing runner still owns preflight, one-active-task exclusion,
result verification, cancellation and recovery status.

As of 2026-11-03, the ordinary bottle Tool directly executes the operator's
entry point and exact arguments below:

```bash
cd '/home/user/Eye in hand' &&
./graspgenx-pick --execute --auto-observe \
  --planning-timeout 120 --speed 18 \
  --approach-speed-factor 1.0 --gripper-close-mode fast --no-view
```

The runner sets `cwd` to the project and launches `./graspgenx-pick` directly,
including the operator-approved `--no-view` option.
The shell entry itself expands to `bottle_pick.py --grasp-generator graspgenx
--motion-planner curobo`, exactly as it does in an interactive terminal.

The ordinary bag Tool directly executes the operator's command:

```bash
cd '/home/user/Eye in hand' &&
./graspgenx-bag-pick --execute --auto-observe \
  --candidate-source geometry \
  --planning-timeout 120 --speed 18 \
  --observe-duration 2 --approach-duration 7 \
  --approach-speed-factor 1.0 --gripper-close-mode fast --no-view
```

The bag shell entry expands to `bag_graspgenx_pick.py` with these exact
arguments, including the operator-approved `--no-view` option.
Bag candidates come from the detected handle geometry, with GPU IK and CuRobo
planning. The continuous bag route passes path1 in both directions without an
angle acceptance or a settling gate there.

Recipient-specific deferred/placement jobs continue to use their separate
adapters. Each new job's `execution_argv` and `execution_cwd` record the actual
command and working directory in the runner's `jobs.json`.

## Local verification

The offline test uses a fake submitter and cannot contact the robot:

```bash
cd '/home/user/Eye in hand'
scheduler_runner_as2w_20261019/.venv/bin/python tests/test_smallbrain_grasp_api.py
```

The API requires Python with `aiohttp`. For this host, the scheduler runner
virtual environment already has it. Production startup must provide:

- `SMALLBRAIN_GRASP_API_TOKEN`: bearer token required on both POST routes.
- `PIPER_RUNNER_TOKEN`: token accepted by the local PiPER runner.
- `--runner-cert`: path to the runner certificate to pin for WSS validation.
- `--cert` and `--key`: TLS certificate and private key for the Tool API.
- `--public-base-url`: the address **SmallbrainToolkit** can actually reach.

Example startup shape (obtain secrets from the existing deployment, never put
them in the command line or a URL):

```bash
SMALLBRAIN_GRASP_API_TOKEN=... PIPER_RUNNER_TOKEN=... \
  scheduler_runner_as2w_20261019/.venv/bin/python \
  tools/smallbrain_grasp_api/server.py \
  --host 192.0.2.10 --port 8896 \
  --public-base-url https://192.0.2.10:8896 \
  --runner-cert /path/to/runner/server.crt \
  --cert /path/to/api/server.crt --key /path/to/api/server.key
```

The IP above is currently DHCP-assigned and must be checked again at deployment.
`gateway_contracts.json` contains a merge-ready snapshot for the current IP;
regenerate its `api_url` values if the IP or port changes.
The SmallbrainToolkit host must trust the API TLS certificate. The adapter
validates the runner's TLS certificate even when it connects over loopback.
The current Toolkit configuration has one shared Gateway/Tool bearer token;
coordinate that token with the Gateway owner rather than inventing a per-tool
token that the Toolkit cannot send.

On this host, `smallbrain-grasp-api.service` has been linked into the user
systemd manager and enabled. It listens on `192.0.2.10:8896` with HTTPS.
The local bearer token is stored in
`/home/user/.config/piper-smallbrain-grasp-api/service.env` (mode 0600).
`launcher.py` reads the already running PiPER runner's credentials at startup;
it does not save the runner token in this repository. Check the service with
`systemctl --user status smallbrain-grasp-api.service`. The Gateway/Toolkit
owner must coordinate its shared bearer token with this service before calls
can succeed; changing that global setting may affect existing tools.

## Atlas registration

The management page is `http://192.0.2.20:8040/`. Its Gateway Base URL is a
discovery source, and scanning another source preserves existing registrations.
These tools do not need to be merged into the team's existing Gateway.

The HTTPS discovery listener was rejected by the scanner. The separate
`smallbrain-grasp-discovery.service` publishes the same two contracts over
read-only HTTP at `http://192.0.2.10:8897`. This listener has only
`GET /tools` and `GET /tools/{tool_id}`. It exposes no execution route and no
credentials; the returned execution URLs still use authenticated HTTPS on 8896.

In the Atlas registry, set Gateway Base URL to `http://192.0.2.10:8897`, click
“保存并扫描”, select each pending grasp tool, then click “单独测试连通性”. The
batch scanner currently reports these IDs as `unmatched`, but the individual
test loads their full contracts and activates their existing registrations.

On 2026-10-28 both grasp registrations became `active`; all 16 previously
active registrations were retained. This confirms metadata discovery only.
`/ui/api/tools` still omits these custom IDs, and checking the authenticated
`/mcp` endpoint returned HTTP 401 without the Toolkit token. MCP publication,
Toolkit trust of the API TLS certificate, and bearer-token coordination remain
unverified. No real grasp POST has been submitted during registration.
