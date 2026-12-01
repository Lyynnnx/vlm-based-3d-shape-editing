import bpy
from mathutils import Vector
scene=bpy.context.scene
if not scene.name.startswith('Duck Color Turntable'): raise RuntimeError('Wrong scene')
meshes=[o for o in scene.objects if o.type=='MESH']
verts=[o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
center=Vector([(max(v[i] for v in verts)+min(v[i] for v in verts))/2 for i in range(3)])
for ob in scene.objects:
 if ob.type=='LIGHT':
  if ob.name.startswith('Key'):
   ob.location=center+Vector((2,-3,5));ob.data.energy=1600;ob.data.size=5
  else:
   ob.location=center+Vector((-3,1,2));ob.data.energy=1100;ob.data.size=5
  ob.rotation_euler=(center-ob.location).to_track_quat('-Z','Y').to_euler()
scene.camera.data.ortho_scale=6.9
scene.render.filepath='/Users/marinazaspa/PycharmProjects/vlm-based-3d-shape-editing/output/presentation/duck_color_test_v2.png'
bpy.ops.render.render(write_still=True)
