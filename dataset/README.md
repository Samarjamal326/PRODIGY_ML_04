# Hand Gesture Landmarks Dataset Schema

This folder holds the structured coordinates dataset compiled for gesture recognition.

## MediaPipe 21 Hand Landmarks Map
Every data record is represented by **21 distinct joints** on a 3D coordinate plane ($x, y, z$), totaling **63 numerical feature columns** and one target class column (`gesture`).

The joints are indexed as follows:
- **0**: Wrist (Origin point)
- **1 - 4**: Thumb (CMC, MCP, IP, Tip)
- **5 - 8**: Index finger (MCP, PIP, DIP, Tip)
- **9 - 12**: Middle finger (MCP, PIP, DIP, Tip)
- **13 - 16**: Ring finger (MCP, PIP, DIP, Tip)
- **17 - 20**: Pinky finger (MCP, PIP, DIP, Tip)

```
       8      12      16      20
       |       |       |       |
       7      11      15      19
       |       |       |       |
       6      10      14      18
  4    |       |       |       |
  |    5-------9------13------17
  3    /                       \
  |   /                         \
  2  /                           \
  | /                             \
  1--------------------------------
                  |
                  0
```

## Coordinate Dataset Column Schema
- **x_0, y_0, z_0**: 3D position of Landmark 0 (Wrist).
- **x_1, y_1, z_1** to **x_20, y_20, z_20**: 3D positions of the remaining 20 joints.
- **gesture**: The target string classification label (`Fist`, `Open Palm`, `Thumbs Up`, `Peace`, `OK`).

## Normalization & Math Transformations
To make coordinate shapes invariant to hand size, distance to camera, and translation location within the image frame:
1. **Wrist Centering (Translation Invariance)**:
   For every joint $i \in [0, 20]$, we subtract the wrist coordinate ($x_0, y_0, z_0$):
   
   $$\mathbf{p}'_i = \mathbf{p}_i - \mathbf{p}_0$$
   
   This centers the wrist at exactly $(0, 0, 0)$.
2. **Maximum Scale Normalization (Distance Invariance)**:
   To adjust for hands closer or further from the camera, we divide all coordinates by the maximum absolute coordinate value of any joint:
   
   $$\mathbf{p}''_{i} = \frac{\mathbf{p}'_i}{\max_{j} \|\mathbf{p}'_j\|_{\infty}}$$
   
   This bounds all feature values to the range $[-1.0, 1.0]$.
