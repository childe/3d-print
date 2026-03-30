import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Create figure
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")

# Define cube vertices
vertices = np.array(
    [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ]
)

# Define cube faces (triangles)
faces = [
    [vertices[0], vertices[1], vertices[2]],
    [vertices[0], vertices[2], vertices[3]],  # bottom
    [vertices[4], vertices[7], vertices[6]],
    [vertices[4], vertices[6], vertices[5]],  # top
    [vertices[0], vertices[4], vertices[5]],
    [vertices[0], vertices[5], vertices[1]],  # front
    [vertices[2], vertices[6], vertices[7]],
    [vertices[2], vertices[7], vertices[3]],  # back
    [vertices[1], vertices[5], vertices[6]],
    [vertices[1], vertices[6], vertices[2]],  # right
    [vertices[4], vertices[0], vertices[3]],
    [vertices[4], vertices[3], vertices[7]],  # left
]


collection = Poly3DCollection(
    faces, facecolors="lightblue", edgecolors="black", alpha=0.7, linewidths=1
)
ax.add_collection3d(collection)

# Set axis properties
ax.set_xlim([-1, 1])
ax.set_ylim([-1, 1])
ax.set_zlim([-1, 1])
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

# Set view angle
ax.view_init(elev=20, azim=45)

plt.title("Cube Display")
plt.show()
