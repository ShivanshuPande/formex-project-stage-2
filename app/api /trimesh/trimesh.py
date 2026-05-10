import trimesh


mesh = trimesh.creation.box()


mesh.export('my_model.stl')


loaded_mesh = trimesh.load('my_model.stl')


print(f"Mesh is watertight: {loaded_mesh.is_watertight}")