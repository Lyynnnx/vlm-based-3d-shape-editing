import bpy, math
from mathutils import Vector
scene=bpy.context.scene
if not scene.name.startswith('Duck Turntable'):
    raise RuntimeError('Expected the separate Duck Turntable scene')
meshes=[o for o in scene.objects if o.type=='MESH']
if not meshes or scene.camera is None:
    raise RuntimeError('Duck mesh or camera missing')
for ob in meshes:
    if ob.data.materials:
        mat=ob.data.materials[0]
        mat.diffuse_color=(1.0,0.82,0.035,1.0)
        if mat.use_nodes:
            bsdf=mat.node_tree.nodes.get('Principled BSDF')
            if bsdf: bsdf.inputs['Base Color'].default_value=(1.0,0.82,0.035,1.0)
verts=[ob.matrix_world @ Vector(c) for ob in meshes for c in ob.bound_box]
center=Vector([(max(v[i] for v in verts)+min(v[i] for v in verts))/2 for i in range(3)])
size=max(max(v[i] for v in verts)-min(v[i] for v in verts) for i in range(3))
cam=scene.camera
radius=size*3.1
for frame in range(1,50):
    angle=2*math.pi*(frame-1)/48 + math.radians(-45)
    cam.location=center+Vector((radius*math.cos(angle),radius*math.sin(angle),size*0.72))
    cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.keyframe_insert(data_path='location',frame=frame)
    cam.keyframe_insert(data_path='rotation_euler',frame=frame)
scene.frame_start=1;scene.frame_end=48;scene.render.fps=24
scene.render.resolution_x=640;scene.render.resolution_y=640;scene.render.resolution_percentage=100
scene.camera.data.ortho_scale=size*1.75
scene.render.image_settings.file_format='FFMPEG'
scene.render.ffmpeg.format='MPEG4'
scene.render.ffmpeg.codec='H264'
scene.render.ffmpeg.constant_rate_factor='MEDIUM'
scene.render.filepath='/Users/marinazaspa/PycharmProjects/vlm-based-3d-shape-editing/output/presentation/duck_turntable.mp4'
bpy.ops.render.render(animation=True)
