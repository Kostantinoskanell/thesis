# 2026-12-14 — T1 sim2sim: Isaac teacher "falls" in MuJoCo (two bridge bugs, not a sim gap)

## Symptom
The Isaac rough-terrain teacher (it250) crosses flat ground in Isaac (4/4). In the MuJoCo bridge
(`src/nmc/locomotion/terrain_mujoco.py`) it "fell" in 4/4 episodes on flat ground after ≈1.1 s.
On heightfield tiles, once the fall check was fixed, it froze after ≈1 m and stood still.

## How it was found
Contact-parameter tweaks (foot condim, friction, cone, timestep) changed nothing, so I stopped guessing.
`scripts/t1_dump_isaac.py` dumped Isaac ground truth: obs, actions, root and joint state, torques, masses and
PhysX dof parameters. The checks were:
1. **Obs bridge:** set the MuJoCo state from the Isaac state and rebuild the 235-dim obs. Every term matched
   with max-abs error 0.0000 (lin/ang vel, gravity, q, qd, last action, height scan). So the bridge was correct.
2. **Physical parameters:** masses match (15.02 vs 15.21 kg; Isaac splits the calf into calf + foot).
   Isaac armature = 0 and PhysX calf max velocity = 15.7 rad/s; neither explained the failure.
3. **Fall detector:** the contact that triggered the "fall" was the Menagerie *head sphere*, which sits
   on the `base` body. In the Isaac Go2 USD, `Head_upper`/`Head_lower` are **separate bodies**, and Isaac's
   `base_contact` termination watches `base` only. The it250 gait is crouched and nose-down (base z dips to
   0.22 m in Isaac too), so the head scrapes the ground. Fix: count only the trunk box as base contact.
   Result: walks 5.5 m in 20 s on flat. Isaac on the same command: 0.27 m/s forward, mean z 0.26 m;
   MuJoCo: 0.28 m/s, mean z 0.26 m.
4. **Heightfield trap:** on an *all-zero* hfield the robot froze, while on a plane it walked. Open-loop actions
   diverged within 1 s. Contacts: 13–16 per foot, normals tilted to nz 0.5 (and lower), median penetration ≈2 cm.
   The cause is Menagerie's very soft foot (`solimp 0.015 1 0.022`) at dt 5 ms: the foot sinks into the hfield
   prisms and catches their side faces. Fix: stiff foot contact (`solimp 0.95 0.99 0.001`, `solref 0.004 1`)
   and 4 MuJoCo sub-steps per Isaac 5 ms physics step, with torque held per 5 ms as Isaac's explicit actuator
   does. Hfield distance then equals plane distance (1.27–1.35 vs 1.29–1.34 m in 5 s); plane results change
   by under 5 %.

## Lessons
* Before blaming a "sim gap", dump ground truth and check the bridge term by term (obs from state, params,
  termination semantics). Here, all of the "gap" was bridge bugs.
* Termination semantics must match the body partition of the source sim's asset, not of the target sim's asset.
* MuJoCo hfields need small penetration: stiff contact and a small timestep, or feet snag on prism edges.
