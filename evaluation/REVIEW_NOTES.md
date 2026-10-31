Image review by Yuxing, 26 October 2026. The official labels were kept unchanged.

- In `India_007232.jpg`, the YOLOv8s alligator-crack box appears to cover a reflection
  or lighting artefact. This is a likely false positive, though the cause is uncertain.
  The YOLO12s box and the original image still need review.
- In `China_Drone_000272.jpg`, the upper-left YOLO12s
  `alligator_crack` box ([0.3, 68.3, 174.4, 193.4]) covers branches rather than road
  cracking. The box check counts it as FP.
  A separate box on the right matches an official D20 annotation; that annotation
  has not been visually confirmed.
- `China_Drone_002185.jpg` has official class `Repair`, and `India_001869.jpg`
  has `D43`. Neither is a target `D40` pothole annotation.
