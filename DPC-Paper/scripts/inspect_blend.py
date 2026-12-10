import bpy
s = bpy.context.scene
print("SCENES", [sc.name for sc in bpy.data.scenes])
for sc in bpy.data.scenes:
    r = sc.render
    print("scene", sc.name, "engine", r.engine, "freestyle", r.use_freestyle, "line_thickness", getattr(r, "line_thickness", None))
    for vl in sc.view_layers:
        fs = vl.freestyle_settings
        print("  view layer", vl.name, "use_freestyle", vl.use_freestyle, "linesets", [(ls.name, ls.linestyle.name if ls.linestyle else None, ls.select_by_visibility, ls.select_silhouette, ls.select_border, ls.select_crease, ls.select_edge_mark, ls.select_material_boundary) for ls in fs.linesets])
print("LINESTYLES", [(l.name, l.thickness, tuple(l.color)) for l in bpy.data.linestyles])
print("TEXTS", [t.name for t in bpy.data.texts])
kinds = {}
for o in bpy.data.objects:
    kinds.setdefault(o.type, 0); kinds[o.type] += 1
print("OBJECT TYPES", kinds)
for o in bpy.data.objects:
    if o.type in ("GPENCIL", "GREASEPENCIL"):
        print("GP", o.name, [m.type for m in getattr(o, "grease_pencil_modifiers", [])], [m.type for m in o.modifiers])
mods = {}
for o in bpy.data.objects:
    for m in o.modifiers:
        mods.setdefault(m.type, 0); mods[m.type] += 1
print("MODIFIERS", mods)
print("MATERIALS", [m.name for m in bpy.data.materials][:30])
print("NODEGROUPS", [g.name for g in bpy.data.node_groups][:30])
