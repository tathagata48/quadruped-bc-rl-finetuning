# data/

`motions/dog_trot.txt`, `motions/dog_pace.txt` - reference dog motions retargeted to the Laikago robot,
copied unchanged from [google-research/motion_imitation](https://github.com/google-research/motion_imitation)
(Apache-2.0, licence in `motions/LICENSE_motion_imitation.txt`).

Format (JSON): `FrameDuration` [s], `LoopMode`, `Frames` = list of 19 numbers per frame:
root position xyz (3), root quaternion xyzw (4), 12 joint angles in URDF joint space
(legs FR, FL, RR, RL; joints abduction, hip, knee). The clip is cyclic but not perfectly so:
the last frame differs from the first by up to 0.16 rad in joint space.
