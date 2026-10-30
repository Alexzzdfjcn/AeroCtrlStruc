"""Top-view overlay of actual Zone boundaries and the generated CAERO boxes."""

from Nastran.output_layout import plot_path

def write_caero_preview(mesh, caero, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from Nastran.caero_geometry import projected_planform
    from Nastran.caero_model import _component_triangles

    figure, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={'width_ratios':[2.3,1]})
    for component in sorted({p.component_name for p in caero.patches}):
        region = projected_planform(_component_triangles(mesh, component))
        polygons = list(region.geoms) if hasattr(region,'geoms') else [region]
        for polygon in polygons:
            x,y = polygon.exterior.xy
            for axis in axes:
                axis.plot(y,x,color='#252525',lw=1.5)
        for patch in [p for p in caero.patches if p.component_name==component]:
            for eta in (patch.span_fractions or [i/patch.nspan for i in range(patch.nspan+1)]):
                y=patch.p1[1]+eta*(patch.p4[1]-patch.p1[1])
                x=patch.p1[0]+eta*(patch.p4[0]-patch.p1[0])
                chord=patch.x12+eta*(patch.x43-patch.x12)
                for axis in axes: axis.plot([y,y],[x,x+chord],color='#007f87',lw=.45)
            for eta in (patch.chord_fractions or [i/patch.nchord for i in range(patch.nchord+1)]):
                for axis in axes:
                    axis.plot([patch.p1[1],patch.p4[1]],
                              [patch.p1[0]+eta*patch.x12,patch.p4[0]+eta*patch.x43],
                              color='#007f87',lw=.45)
    axes[0].set_title('MA37: Zone boundaries / CAERO1 mesh')
    axes[1].set_title('Real elevator: complete span')
    elevator=[p for p in caero.patches if p.component_name=='elev']
    if elevator:
        axes[1].set_xlim(-1.8,1.8)
        axes[1].set_ylim(max(p.p4[0]+p.x43 for p in elevator)+.3,
                         min(p.p1[0] for p in elevator)-.3)
    for axis in axes:
        axis.set_aspect('equal', adjustable='box')
        axis.set_xlabel('Y (m)');axis.set_ylabel('X aft (m)')
        axis.grid(alpha=.15)
    axes[0].invert_yaxis()
    figure.tight_layout()
    figure.savefig(plot_path(path),dpi=150)
    plt.close(figure)
    return path
