# Parameterized pick and place

The public interface contains only a source location, destination location and
object type.  Edit `locations.yaml` for calibrated observation/release poses
and optional approach/retreat poses.  Edit `objects.yaml` for object modes and
their perception/grasp adapters and phase-specific `motion_speeds_percent`.

The bag adapter exposes `home`, `observe`, `approach`, `lift`, `transfer`,
`release`, and `retreat` speeds as integer controller percentages from 1 to
30.  The generated task and cycle configs carry these values to the actual
motion commands; they are not report-only metadata.

`cycle.auto_enable_arm: true` makes both homing stages perform a bounded
automatic startup: healthy Slave standby/CAN feedback is accepted, disabled
J1–J6 are enabled, and CAN/MOVEJ is selected before planning. Controller faults,
motor protection and another active control mode remain hard failures.

`observe` and `release` are required. `approach` and `retreat` are optional:
the bag adapter computes the approach from live geometry and reuses it for the
post-release retreat when either value is omitted.

```bash
./pick-and-place basket table takeout_bag --check
./pick-and-place basket table takeout_bag --execute
```

Chinese aliases are accepted:

```bash
./pick-and-place 筐子 桌面 外卖袋 --check
```

The complete bottle table-to-basket cycle uses the user endpoints in
`locations.yaml`, injected into the bottle-only task config:

```bash
./pick-and-place table basket bottle --execute
```

As of 2026-10-10, the bottle cycle uses 18% controller joint speed for
observation, approach, lift, loaded transfer, empty retreat and return home.
Bottle continuation entries also default to 18%; their speed limit is 18%.
Controller speed is not a guarantee of constant physical velocity.
This setting supersedes the previous 5% transfer / 10% home defaults; the
2026-10-05 successful run records remain historical evidence at those speeds.
Hardware logs include a completed 18% cycle; the endpoint-only change below
has been verified offline and still needs hardware validation. Bag settings are unchanged.

As of 2026-10-11 the default bottle profile is `fixed_waypoints`: after the
40 mm lift it moves directly to image 1, then image 2, releases, returns to
image 1 and finally reaches joint zero. Each leg sends exactly one MOVEJ endpoint.
They do not stream intermediate targets, freeze a virtual trajectory clock,
or automatically resend the endpoint when stopped short. The controller waits
for fresh, stable arrival feedback within 0.3 degrees, then checks actual
joints and gripper state before proceeding. The fixed post-lift legs do not
apply the table/object geometry model. An arrival/check failure blocks
release or the next leg. These post-lift legs have no path planning or sampling.
During travel, stop requests, CAN freshness, driver
health, joint limits, generic holding checks and motion timeouts remain active;
intermediate geometry and joint-corridor checks are disabled for these legs.
The old low folding, separate J1 turn and 80 mm retreat are removed from the
default flow. Image 1 is `[98.718,32.495,-93.720,-1.289,25.192,0.584]` degrees;
image 2 is `[103.591,112.712,-133.355,-5.707,31.718,0.000]` degrees. After zero,
the existing empty-gripper closing policy remains. The former infinite table-plane model
reports a collision there; this manually specified sequence uses joint/gripper
feedback without that geometry model. Approach and lift retain their geometry
checks. The fixed-point sequence has only been tested offline.

Bottle approach still uses a live joint-path tolerance of 1 degree per axis. A deviation
above 1 degree and at most 2 degrees keeps the currently issued target for up
to 3 seconds of feedback correction; streamed motion freezes its virtual
trajectory time and resumes when deviation returns to at most 0.8 degrees.
Larger or persistent deviations stop. Actual geometry, joint limits, feedback
freshness and grip checks remain active during correction; collision or load
failures do not enter this recovery window. Final arrival/release/zero tolerances
remain 0.3 degrees. `path_recovery.jsonl` records waits and resumes, and
`path_recovery_failure.json` saves the exact failed sample and per-axis deviation.

Before loaded transfer, the bottle keeps its 400 mNm command and 0.75 mm
feedback preload. The acceptance window now requires a median absolute torque
of 0.25–0.62 N·m, ten fresh samples over at least 0.4 seconds, and at most
0.2 mm opening spread. The 2026-10-10 run settled at 0.274–0.2885 N·m with a
stable opening, below the previous 0.30 N·m gate. Contact seating and lift
thresholds are unchanged, as are the 0.65 N·m sustained / 0.75 N·m hard
overload guards. A four-second hold timeout now saves the recent samples,
window torque and opening spread in `transfer_hold_failure.json`.

The bottle opening policy is shared by preparation, basket release and reset:
one maximum-opening target, 200 mNm command effort for preparation and 100 mNm
for release. Opening feedback torque is logged without the legacy 0.22 N.m
single-sample trip. Fresh feedback, driver health, arm stationarity, final
stable opening and the 25-second timeout remain required; blocked opening
does not increase command effort or advance to arm motion. This fixes the
2026-10-05 opening interruption after successful detection and planning.
Closure/contact and loaded-transfer checks retain their separate policies.

Multi-axis bottle approach now uses feedback-paced synchronized setpoints
before the usual endpoint acknowledgement. The 2026-10-05 pregrasp trace let
J2 reach 85.6 degrees while J3 was still at -49.1 degrees, entering the
4 mm expanded bottle margin at link8 despite the nominal path being clear.
The revised approach keeps command/feedback separation within 0.48 degrees,
retains measured collision and table guards, and logs the exact pose if one
trips. Single-axis wrist rotation still uses one endpoint command.

The unchanged open-jaw stop from that exact run can be resumed using:

```bash
.venv/bin/python examples/piper_samples/bottle_resume_after_approach_collision.py \
  --source-run results/user_samples/20261005_161219_bottle --execute
```

This single-use entry accepts only a pregrasp `can:link8` interruption with no
closure/lift artifacts. It verifies live pose/opening and upper-bottle depth,
then replans the remaining full cycle before any motion. During the short
pregrasp rejoin, only link8's artificial cylinder radius margin is omitted:
the measured bottle must stay at least 2 mm away, the planned gap cannot
decrease, and every other expanded collision pair remains checked. The
endpoint must recover the full bottle margin. Omit `--execute` to inspect that
rejoin offline without connecting hardware. A changed pose or actual physical
collision is rejected rather than replaying an unknown recovery route.

Bottle startup and each post-planning movement now wait for fresh joint,
controller, motor and gripper packets instead of failing on the first stale
SDK cache read. Startup waits up to 10 seconds while the camera thread becomes
ready; after planning, the wait is bounded at 1.2 seconds and sends no command
until CAN timestamps advance. Driver faults, disabled motors and a timeout
remain hard failures and are saved in `can_feedback_refresh.json`.

The bottle approach stream also accounts for the measured 0.341-degree stationary J4/J6
encoder step. Its 0.30/0.20-degree pause/resume window prevents a 0.253-degree
quantisation reading from repeatedly freezing interpolation; commanded joint
limits and collision checks remain unchanged.

The bottle task uses its own `a beverage bottle.` detector pass before SAM,
instead of the mixed bottle/can/snack/package prompt. This prevents label
competition from discarding a visible bottle as `package`; no package label is
converted into a bottle. The existing three-dimensional geometry, target
uniqueness, opening, IK and collision checks still follow detection. The
current bottle config disables extra observation movement and uses the single
configured table view. Even with extra movement enabled in another config, a
semantic miss at a nonzero six-axis view cannot invoke the old zero-region
J5-only tilt; the original missing-bottle error is retained.

Bottle candidate search now validates the executable staged approach before
accepting a grasp, and continues to other candidates when its asynchronous
envelope is unsafe. An additional orientation-before-descent profile is
checked with the same meshes, corner envelopes and 40 mm finger/table
clearance. Approach planning uses at least the live
guard's 4 mm object margin. Successful plans include their checked approach
route; no extra observation capture or movement is introduced.

Bottle planning uses `first_fully_feasible`. It retains the configured height,
pitch and visibility order, solves each candidate's pregrasp/grasp IK once,
and immediately checks the existing endpoint collision, finger/closure geometry
and camera clearance requirements. Only a passing endpoint proceeds to the
approach and 40 mm loaded-lift path checks. The first fully checked candidate
returns immediately; a rejection advances to the next candidate. There is no
four-comparison wait or candidate-count cap. Transfer, opening, return and home
do not affect fixed-waypoint grasp-candidate feasibility. This policy does not
guarantee the shortest route among all feasible candidates.
`candidate_search` records evaluated/remaining candidates, endpoint attempts,
endpoint passes, full-path attempts and the selected index. `full_path_attempts`
now counts only candidates that passed the endpoint checks; compare IK calls
and elapsed time as well when evaluating performance against historical logs.

The bottle-only `continuous_close_profile: torque_threshold` now confirms
grasping on the first healthy feedback sample whose absolute motor torque is
strictly greater than 0.5 N·m. Exactly 0.5 N·m continues closing. Both continuous
and diagnostic closure use this rule, without diameter matching, centering
strokes, stable-opening windows or a second lower-force acceptance window.
Closing advances 0.5 mm feedback targets with a 620 mNm drive command. When
feedback follows the target, the minimum interval is 80 ms (previously 100 ms);
a lagging jaw retains the 500 ms preload interval. After confirmation it
immediately switches to a local 0.75 mm preload at 500 mNm.
Opening feedback only paces movement and supplies the hold target. Fresh enabled
feedback, driver/arm health, stop requests, the 45-second timeout and the
0.75 N·m instantaneous hard limit remain active. `contact.json` records
`torque_threshold_grasped` and the exact triggering sample; this does not claim
independent left/right contact sensing. Loaded-transfer guards keep their
separate policy, and accept both this record and historical seated records.

The torque-grasp path preserves its original 500 mNm bounded hold through lift
and fixed-point transfer; it does not issue the old second 400 mNm preparation.
Loaded stops preserve the last bounded hold instead of the shared empty-jaw
100 mNm stop command. Historical seated grasps retain their separate preparation.
The specific `20261012_102538_bottle` pre-transfer hold stop can be admitted with
`bottle_resume_release.py --source-run <source> --execute --confirm-held` only
after the verified 40 mm lift and before any fixed transfer/release action.
Recovery validates live stationary feedback, restores one bounded 500 mNm hold,
then executes the existing four fixed endpoints. It never repeats the grasp/lift.

For an explicitly confirmed unchanged stopped grasp, `bottle_pick.py --execute
--resume-run <source> --confirm-target-in-gripper --resume-complete-cycle`
revalidates the current pose/opening/clearance and replans the lift
before closing. With `fixed_waypoints` it uses the current configured image 1
and image 2, and claims the source
once to prevent replay. It does not home, reopen or revisit the observation
pose before continuation. Omitting `--resume-complete-cycle` retains the older
lift-only resume behavior.

The base `examples/piper_samples/config.json` also contains these two fixed
endpoints. Configurations missing the required image 1 or image 2 are rejected
before camera/CAN startup; no implicit J1-angle fallback is used.

For the bottle adapter, `examples/piper_samples/config.json` selects a
measured straight-wall grip 70–100 mm above the tabletop. Cap-depth failure no
longer prevents body-grip candidates, but the whole bottle still has to clear
the wrist camera. Without a reliable top measurement, planning uses a
conservative RGB-silhouette height envelope and may stop before motion. Do not
reduce this envelope by guessing. If the physical bottle height is measured,
set all three bottle-only fields in the task config:

```json
"verified_bottle_height_m": 0.180,
"verified_bottle_height_uncertainty_m": 0.002,
"verified_bottle_height_source": "ruler measurement of this bottle"
```

These values are an example, not calibrated values for the current bottle.
The entered height is cross-checked against RGB-D evidence; normal IK,
collision, gripper-contact and transfer checks remain mandatory. `--check`
checks only fixed waypoints, not a live bottle grasp.

The 2026-09-22 bottle trace identified an intermediate MOVEJ path issue: J5
lagged the other axes during a single observation-to-pregrasp command. The
bottle adapter now rotates J5 while high, moves to pregrasp, then uses short
final descent waypoints. It checks asynchronous joint-box corners before
motion and actual finger/table clearance during motion. The side photo and
recorded trace resolved the prior `grasp_table_contact_reviewed` hold; that
bottle-only flag is now true. If another physical contact occurs, set it back
to false before retrying. The bag adapter is unchanged.

Bottle approach now advances intermediate waypoints as soon as all axes are
within the existing strict 0.3-degree position tolerance and all three feedback
packets have updated since the command. It sends each intermediate target once,
without the former per-waypoint 10-sample/0.4-second settling dwell. Only the
final `grasp` endpoint retains a settling check. This is feedback-gated endpoint
handoff, not a claim of blended Cartesian motion. Wrist-before-descent staging,
asynchronous-envelope planning, live table/camera clearance, nominal limits,
holding feedback, stop requests and motion timeouts remain enforced. Repeated
outer approach collision calculations have been removed; `approach_bottle`
still checks each segment before sending it and guards actual poses in motion.

Pregrasp and grasp IK now use a separate 1.5-degree dynamic joint-limit margin.
The recorded 20260923_111207 plan put J5 at about -69.4 degrees, leaving only
0.6 degrees before the nominal -70-degree limit; normal MOVEJ feedback lead was
enough to trip the strict live guard. That candidate is now rejected before
motion and the search continues. Offline replay selects a roughly -58.0-degree
pregrasp and -56.3-degree grasp while preserving camera, table, transfer and
return-home checks. The live nominal-limit guard itself is not relaxed.

If the arm is still empty, open, and stationary at the pregrasp pose from that
exact `20260923_111207_bottle` failure, it can replan and continue without first
tracing the old near-limit path back to the observation pose:

```bash
.venv/bin/python examples/piper_samples/bottle_pick.py --execute \
  --resume-approach-run results/user_samples/20260923_111207_bottle \
  --planning-timeout 120 --no-view
```

This entry point accepts only a source run whose error is the J5 nominal-limit
stop and which has no close/contact/lift artifacts. Before sending motion it
requires the live arm to remain within 0.5 degrees of the recorded pregrasp,
the jaws to be open and unloaded, and live upper-bottle depth inside the saved
3-D geometry. It then performs a fresh full approach/lift/transfer/release/home
plan with the new margin. It does not weaken or auto-clamp the live limit guard.

Both bottle closure functions no longer compare arm joints to the pre-close
pose or abort with a joint-stillness error. Arm health/limits and gripper force,
freshness, contact seating and hold checks remain live. Closure logs now record
joint feedback for diagnosis without using it as a stillness gate. Continuous
closure still advances through feedback-controlled jaw targets without camera
recapture or per-step settling, retaining the final loaded-contact confirmation.
No shared controller or bag strategy/configuration is changed by this policy.

The 20260923_122915 run reached a stable post-centering window at 64.0 mm and
about 0.60–0.625 N.m, then a 620 mNm *holding* command produced one -0.690 N.m
sample. The contact command is still bounded, but accepted seating now changes
to a 500 mNm holding command and revalidates a fresh 0.40–0.62 N.m window. A
single sample between 0.65 and 0.75 N.m is not accepted as stable contact but
may age out of the window; 0.75 N.m remains an immediate hard stop, and a
sustained median above 0.62 N.m still stops before lift.

That run can continue only while the bottle and arm remain unchanged:

```bash
.venv/bin/python examples/piper_samples/bottle_resume_after_force.py \
  --source-run results/user_samples/20260923_122915_bottle \
  --execute --confirm-held
```

The continuation proves the recorded centering window, checks the current
grasp pose/opening, replans lift/transfer/home, sends one lower-force hold, and
requires new stable feedback before lifting. It is single-use and never
replays the close search.

The visible approach shake in the same run came from six separate 2-degree
MOVEJ descent endpoints. Planning now first tests one direct endpoint; if the
full asynchronous joint box is unsafe, it leads with J3 once and then sends the
final grasp endpoint. The recorded scene selects this two-leg `elbow_lead`
profile with at least 76.96 mm modeled finger/table clearance on those two
legs. The six-step route remains only as a fail-safe fallback.

After the clockwise J1 turn has reached the basket side, the bottle route now
sends one feedback-paced synchronized stream to the fixed release pose.  A
single distant MOVEJ endpoint is not used here: PiPER starts its axes at
slightly different times, so line-corridor monitoring can otherwise reject the
normal first 0.1 seconds and the unchecked asynchronous joint box contains
unsafe bottle poses.  The synchronized stream advances small on-line setpoints,
pauses virtual trajectory time when any axis lags, retains live held-bottle
collision/force checks, and performs one final settled endpoint check.  After
the opening feedback proves release, the empty tool uses the same mechanism for
one 80 mm retreat and the checked direct path to joint zero, then closes the
empty gripper.
Encoder feedback may quantise at most 0.3 degrees beyond an exact hard-boundary
target; all commanded targets remain strictly inside the nominal limits.

The precise `20260923_135029_bottle` interruption occurred after the clockwise
turn and before release. If and only if the arm and bottle have not moved, the
bottle is visibly still held, and the basket release/retreat area is clear, it
can finish without re-grasping:

```bash
.venv/bin/python examples/piper_samples/bottle_resume_after_transfer_corridor.py \
  --source-run results/user_samples/20260923_135029_bottle \
  --execute --confirm-held
```

The continuation accepts only the recorded corridor-stop signature, completed
`clockwise_turn`, unchanged live joints/opening/holding effort, and absence of
any prior release/result/claim. It rechecks the remaining path before claiming
the source run and is single-use.

## Bottle geometry recovery and bounded active observation

The bottle adapter first tries the original single-view component fit. If it
fails, disconnected depth inside the same semantic bottle mask may be combined
only after independent fragment/cylinder, spatial-envelope and RGB-outline
checks. Original geometry thresholds remain unchanged. `measurement.json`
records typed rejection codes, diagnostics, and the fragment recovery evidence.

For an explicitly retryable geometry failure in `--execute` mode,
`bottle_active_perception` in the bottle task config enables at most two extra
observations, with candidate camera offsets of 30 mm left/right from the first
view. A valid new single view is preferred; otherwise up to three views can be
jointly fitted after target identity, world-coordinate feature motion, mask,
depth, table and calibration checks. Each view uses its own measured joints.
No depth is invented and no ICP alignment is used to hide target movement.
Preview mode and an explicit pixel selection never move for this recovery.

All side-view trajectories must pass the model and observed-free-space checks
before motion. Unknown depth and the camera's rear blind region are not treated
as empty. The current eye-in-hand capture cannot certify the camera's new rear
swept volume, so both lateral candidates can be rejected until a safe observation
corridor is independently taught/verified and represented in the planner, or an
external scene map is supplied. This version intentionally has no blind-space
override; merely changing a setting or supplying an endpoint is not a certificate.
Same-view recovery now covers two bounded cases and does not require lateral
motion for either recorded fixture: independently consistent depth fragments
inside one semantic mask, and a 1.5–1.8 mm borderline RGB silhouette residual
only when depth agreement is at least 95%, depth RMS is at most 1.5 mm, at
least eight cross-sections and 200 body points are present, and depth-only vs.
refined diameter differs by at most 4 mm. Each failed condition retains the
original 1.5 mm rejection rule.

`active_perception.json` records accepted/blocked views and failure reasons;
`active_views/` preserves individual images, masks, measurements and plans.
The default 60-second budget is checked at computation/capture boundaries and
during motion. An in-progress capture may finish later, but no new action begins
after the budget is observed expired. Driver, stop, target-movement and motion
failures abort rather than trying another side. The legacy semantic-miss tilt,
if used first, consumes one of the same two additional-view slots.

See `docs/bottle_active_perception_20260922.md` for offline replay results and
the remaining real-device commissioning scope. Bag routing/configuration and
the shared controller are unchanged.

When the arm is **still at the failed 20260922_155829 grasp pose** and the
bottle is unchanged, this command closes and lifts only; it does not home or
transfer. It aborts before movement if live joints, gripper feedback, or the
upper bottle RGB-D image differ from that stopped run:

```bash
.venv/bin/python examples/piper_samples/bottle_pick.py --execute --resume-run results/user_samples/20260922_155829_bottle --no-view
```

At the current near-camera pose, depth coverage can be insufficient even
while the bottle remains between the fingers. Once the operator has visually
confirmed that placement, add `--confirm-target-in-gripper` to use that
confirmation instead of matching the previous RGB-D image. Live arm pose,
opening, tabletop clearance, closure geometry, motor health, contact seating
and torque limits still apply. The log explicitly records operator confirmation
and does not claim successful depth verification. Only the first-contact search
band allows the measured 1 mm diameter mismatch; final grip acceptance stays
unchanged. This option is restricted to in-place resume.

Bottle lifts now raise J2 first to create clearance before adjusting the wrist.
Both legs are checked before closing, including the tilted bottle bottom and
independently progressing joints, and actual feedback is guarded during travel.

The bottle transfer's clockwise J1 span has a bottle-only bounded allowance
above its nominal 180-degree policy limit. Legacy effective configs default to
1 degree; the current task explicitly configures 3 degrees because the fixed
basket release and the 2026-09-23 live grasp require 182.023 degrees. Values
above 3 degrees are rejected. This applies only to total transfer travel: the
release pose, clockwise direction, nominal joint limits, arrival tolerances and
full collision checks are unchanged. Transfer plans record the configured
allowance and actual excess in `j1_span_policy`.

Do not treat a stalled encoder or small motor torque alone as proof of bottle
contact. The resume still requires contact feedback before lifting.

## Object separation and held-bottle continuation

`resolve_task` selects the adapter using `objects.yaml`: `takeout_bag` (mode 1)
uses `build_gbag3_files` and the bag cycle; `bottle` (mode 2) uses
`build_bottle_files`, `bottle_cycle.py` and `bottle_pick.py`. Grasp strategies and
task configs are separate; CAN communication, guards and homing utilities are
shared. Bottle changes must not rewrite the bag strategy/config to emulate a
bottle. Shared-runtime changes require both object families' regression tests.

The held-bottle continuation for `20260922_165047_bottle` was physically
completed in `20260922_170720_bottle_resume_release`. Do not replay it. The
operator confirmed placement, but reported excessive height during the turn.
The previous code/config snapshot is `results/bottle_high_transfer_before_lower_20260922.tar.gz`.

The historical bottle-only `bottle_transfer.profile: low_v2` described below
remains available for old explicit configs. The current default is
`fixed_waypoints` as described above. The old low profile retains its release
pose and clockwise J1 direction. The wrist is adjusted after a modest J2 move
selected from 80, 78, 76, 74, 72, 70 degrees, before folding to
J2=40, J3=-45, J4=0, J5=45, J6=0. Shoulder and
elbow alternate in bounded legs at the basket, rather than extending one joint
through its whole range first. A 0.50 m base-frame bottle-top ceiling rejects a
new grasp if it cannot use this low route; it never silently falls back to the
high route.

The `173542_bottle` failure exposed why the preparation must depend on the
fresh grasp: the old fixed 80-degree J2 preparation passed for the earlier
wrist pose, but the new grasp's wrist turn predicted a -12.85 mm table-plane
clearance. Grasp and lift themselves had a valid candidate. The bounded
preparation search now checks a 20 mm preparation margin, full collision
geometry, opening and return-to-zero for the selected route. It preserves the
10 mm runtime table guard, 8 mm grasp-camera clearance and joint-limit margins.
Cancellation and the caller's planning deadline end the search immediately.
There is no automatic high-route fallback or tolerance relaxation.

Replaying that failed RGB-D scene selects J2=72 degrees, with a 24.96 mm
minimum carried-bottle/table-plane clearance and a 0.437 m maximum bottle-top
base-frame Z. The camera clearance at grasp is 9.58 mm. These remain offline
model results. `planning_failure.json` now distinguishes a downstream transfer
failure from failure to find a grasp, and retains the per-preparation reasons.

Replaying the recorded bottle geometry offline gives a predicted peak bottle
top Z of 0.423 m (previous recorded-motion model: 0.915 m) and a minimum carried
bottle/table-plane clearance of 24.5 mm. These are model values, not physical
measurements or a new real-device acceptance.

After opening at the calibrated release pose, the low profile retreats upward
80 mm and returns all six joints to zero with the jaws kept open. The released
bottle is stationary in the retreat collision model, not attached to the moving
gripper. A failure to open, a load/geometry fault or an incomplete waypoint stops
the chain; it does not proceed to home. Basket walls, bottle tumbling, cables
and other objects are not modelled and require operator supervision.

With the bottle replaced on the table, arm enabled in CAN/MOVEJ and SDK/ROS
camera programs closed, rerun the complete bottle task:

```bash
./pick-and-place table basket bottle --check
./pick-and-place table basket bottle --execute
```

The initial stage accepts zero, the configured bottle observation pose, image 1
or image 2. At image 2 it checks open-jaw feedback, returns through image 1
and homes; at image 1 it homes directly. At zero it sends no motion. At the observation pose it
also sends no motion and proceeds to a new stationary RGB-D capture and full
planning, allowing a planning-stop retry without unnecessary homing. Other
starts are refused. This bottle-specific startup
does not auto-enable a disabled/sagged arm. Then a fresh observation/planning
run handles the newly placed bottle. It does not reuse the old bottle position.

For a future **still-held** successful lift, `bottle_resume_release.py
--source-run <run>` defaults to offline checks without CAN/camera; actual
continuation requires `--execute --confirm-held`. Never start the complete
cycle while holding a bottle. The source claim prevents replay even after an
interruption. Empty-arm-only return from the fixed release pose is available
with `bottle_resume_release.py --home-only --execute`.
