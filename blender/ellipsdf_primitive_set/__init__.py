"""EllipSDF primitive sets in Blender.

Imports the primitive-set JSON that the EllipSDF app saves for Unity
(File → Save primitive set) onto a Blender armature.  Every primitive becomes
an object with a superquadric Geometry Nodes shape; the joint curves reshape
the primitives from the armature's pose on every frame, and multi-bone
primitives follow their bones like skinned vertices.  Results can be baked to
keyframes for rendering or export.

The file parsing and the math (``primitive_set_data``, ``primitive_runtime``)
do not need ``bpy``; everything Blender-specific is in ``blender_addon``.
"""

bl_info = {
    "name": "EllipSDF Primitive Sets",
    "author": "EllipSDF",
    "version": (1, 1, 0),
    "blender": (4, 2, 0),
    "location": "File > Import > EllipSDF Primitive Set (.json); View3D > Sidebar > EllipSDF",
    "description": "Import EllipSDF primitive sets (superquadrics + joint curves) and drive them "
                   "from the armature's animation",
    "category": "Import-Export",
}


def register():
    from . import blender_addon
    blender_addon.register()


def unregister():
    from . import blender_addon
    blender_addon.unregister()
