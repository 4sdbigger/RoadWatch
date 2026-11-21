Image review by Yuxing, updated 21 November 2026. Compared the original images, saved YOLOv8s and YOLO12s annotated images, and official XML boxes. The official labels were kept unchanged.

- In `India_007232.jpg`, the YOLOv8s and YOLO12s `alligator_crack` boxes cover
  the same pale patch on the road. No crack network is visible in the original image,
  and the official XML has no target damage box. Both detections are false positives;
  the pale patch may be a lighting or surface-colour change.
- In `China_Drone_000272.jpg`, the upper-left YOLO12s
  `alligator_crack` box ([0.3, 68.3, 174.4, 193.4]) covers branches rather than road
  cracking. The box check counts it as FP.
  The right-hand YOLO12s box ([368.6, 213.6, 482.2, 387.5]) overlaps the official
  D20 box ([370, 219, 507, 386]). Visual review shows an irregular pale road patch,
  but the image does not clearly show an alligator-crack network there. The
  prediction remains a box-level match to the official annotation; its visual
  damage class remains uncertain.
- `China_Drone_002185.jpg` has official class `Repair`, and `India_001869.jpg`
  has `D43`. Neither is a target `D40` pothole annotation.
