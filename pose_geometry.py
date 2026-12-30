"""Phase 8. Pose an upright stylized biped in drawing coordinates (+Z toward the viewer)."""
import numpy as np


def axes(direction, up=(0., 0., 1.)):
    a = np.asarray(direction, float)
    a = a / np.linalg.norm(a)
    b = np.cross(up,a)
    if np.linalg.norm(b)<1.e-5:
        b = np.cross([0.,1.,0.],a)
    b /= np.linalg.norm(b)
    return np.array([a,b,np.cross(a,b)])


def hinge(root, tip, length, pole):
    """Equal-length two-bone IK with a pole specifying the plane of flexion."""
    line = tip-root
    span = np.linalg.norm(line)
    if span < 1.e-6:
        raise ValueError("Coincident limb endpoints")
    direction = line/span
    bend = pole-np.dot(pole,direction)*direction
    if np.linalg.norm(bend)<1.e-6:
        bend = axes(line)[1]
    height = np.sqrt(max(0.,length**2-(span/2)**2))
    return (root+tip)/2 + height*bend/np.linalg.norm(bend)


def anchors(parts):
    """Read generated guide IDs, legacy near/far anchors, or named hand-authored parts."""
    ends,core = [],[]
    body = head = None
    for part in parts:
        name = part["name"].lower()
        role = name.split("-",1)[-1]
        s = np.asarray(part["solids"][0],float)
        if role in ("body","torso","overalls"):
            body = s
        if role=="head":
            head = s
        if role in ("near","far") or role.split()[-1] in ("glove","shoe","boot","hand","foot"):
            ends.append((part,s))
        elif role.split()[-1] not in ("leg","sleeve","sole","cuff","collar","arm"):
            core.append(part)
    if head is None or body is None or len(ends)!=4:
        raise ValueError("Pose needs a head, a torso, two hands and two feet in the parts guide")
    # Legacy guides lack labels. Compare the two ends on each image side,
    # since a raised foot can project higher than the opposite glove.
    groups = {"hand":[],"foot":[]}
    def rank(item):
        part,s = item
        label = part.get("anatomy",part["name"]).lower()
        if label.endswith(("glove","hand")):
            return -np.inf
        if label.endswith(("boot","shoe","foot")):
            return np.inf
        return s[1]
    ends.sort(key=lambda item:item[1][0])
    if all(np.isinf(rank(item)) for item in ends):
        # Labeled poses can cross the center line.
        for item in ends:
            kind = "hand" if rank(item)<0 else "foot"
            groups[kind].append(item)
    else:
        for group in (ends[:2],ends[2:]):
            for kind,item in zip(("hand","foot"),sorted(group,key=rank)):
                groups[kind].append(item)
    limbs = {}
    for kind,pair in groups.items():
        if len(pair)!=2:
            raise ValueError("Pose needs two hands and two feet")
        # A tip on the outline can have signed depth +0 or -0. The guide's
        # depth label is authoritative. Manual guides use relative depth.
        def order(item):
            part,s = item
            role = part["name"].lower().rsplit("-",1)[-1]
            return ({"near":1,"far":-1}.get(role,0),s[2],s[0])
        for near,(_,s) in enumerate(sorted(pair,key=order)):
            limbs[kind,bool(near)] = s
    return core,head,body,limbs


def standing_fit(guide,source):
    """Recover a frontal standing pose when connected color regions span several parts."""
    from illustration import read_art
    from rear_geometry import assembly
    _,mask = read_art(source)
    rows,cols = np.nonzero(mask)
    top,left = int(rows.min()),int(cols.min())
    cut = mask[top:rows.max()+1,left:cols.max()+1]
    h,w = cut.shape
    if h<w or (cut & cut[:,::-1]).sum()<.94*cut.sum():
        return None
    # Preserve a well-localized guide even if the drawing is symmetric.
    # Only recover masks that span the body or collapse to a narrow strip.
    def unreliable(part):
        x,y,_,rx,ry,*_ = part["solids"][0]
        role = part["name"].rsplit("-",1)[-1]
        if role=="head":
            return y>top+.48*h or max(rx,ry)>.48*w
        if role in ("torso","body"):
            return abs(x-left-w*.5)>.2*w
        if role in ("near","far"):
            return min(rx,ry)<.025*h or max(rx,ry)>4*min(rx,ry)
        return False
    if not any(unreliable(part) for part in guide["parts"]):
        return None
    # Horizontal scans must show a torso between two hands and split legs below.
    def runs(y):
        spans = np.flatnonzero(np.diff(np.r_[0,cut[y],0])).reshape(-1,2)
        return spans[np.diff(spans,axis=1).ravel()>.045*w]+left
    scans = {y:runs(y) for y in range(int(.38*h),h)}
    arms = [y for y,s in scans.items() if len(s)==3 and y<.83*h and
            s[1,0]<left+w*.5<s[1,1] and np.diff(s[1])[0]>.22*w]
    legs = [y for y,s in scans.items() if len(s)==2 and y>.72*h and
            s[0,1]<left+w*.5<s[1,0]]
    if len(arms)<.055*h or len(legs)<.12*h or max(arms)>=max(legs):
        return None
    cx = left+(w-1)*.5
    neck_start = int(.22*h)
    neck = neck_start+int(cut[neck_start:min(arms)].sum(1).argmin())
    if neck<.24*h or min(arms)-neck<.06*h:
        return None
    middle = np.median([scans[y][1] for y in arms],axis=0)
    b = (middle[1]-middle[0])/2
    cy = top+(neck+max(arms))*.5
    head_width = np.percentile(cut[:neck].sum(1),90)*.5
    head = [cx,top+neck*.65,0,head_width*.86,neck*.385,head_width*.86,0]
    body = [cx,cy,0,b,(max(arms)-neck)*.55,b*.9,0]
    # Recenter only the generated scaffold. Keep the original vector paths,
    # ink, surface corrections and the detected garment choices.
    parts = []
    for p in guide["parts"]:
        role = p["name"].split("-",1)[-1]
        if role=="core":
            solids = [s for s in p["solids"] if abs(s[0]-cx)<.88*b and s[1]<top+max(arms)]
            if solids:
                parts.append(dict(p,solids=solids))
            continue
        if role in ("near","far"):
            continue
        if role in ("body","torso","head"):
            solid = head if role=="head" else body
        elif role=="cap":
            solid = [cx,top+neck*.36,0,head_width*.98,neck*.37,head_width*.94,0]
        elif role=="brim":
            solid = [cx,top+neck*.36,.76*head_width,.83*head_width,.10*neck,.46*head_width,0]
        elif role=="nose":
            solid = [cx,top+neck*.76,.85*head_width,.32*head_width,.28*head_width,.36*head_width,0]
        else:
            parts.append(p)
            continue
        parts.append(dict(name=p["name"],solids=[solid],join=b*.045))
    for kind,levels in (("hand",arms),("foot",legs)):
        band = levels[len(levels)//2:] if kind=="foot" else levels
        for i,side in enumerate(("left","right")):
            spans = np.array([scans[y][0 if i==0 else -1] for y in band])
            rx = np.percentile(spans[:,1]-spans[:,0],85)*.5
            ry = min((max(band)-min(band))*.53,rx*1.12)
            x = float(np.median(spans.mean(1)))
            y = top+max(band)-ry
            label = "near" if i else "far"
            parts.append(dict(name=f"{side}_{kind}-{label}",anatomy=f"{side}_{kind}",
                              solids=[[x,y,0,rx,ry,rx,0]]))
    new = dict(guide,parts=parts)
    if guide.get("rear_solids") and guide.get("rear_plan",{}).get("style"):
        yy,xx = np.ogrid[:mask.shape[0],:mask.shape[1]]
        masks = dict(face=mask & (yy>=top+.30*neck) & (yy<top+neck),
                     torso=mask & (yy>=cy-b) & (yy<=cy+b) & (abs(xx-cx)<=b),
                     hat=mask & (yy<top+neck*.4))
        new["rear_solids"],new["back_marks"] = assembly(masks,guide["rear_plan"]["style"])
    return new


def prepare(guide,source=None):
    if "pose" in guide:
        raise ValueError("Pose already present. Replay the saved guide with --parts alone")
    standing = None
    if source is not None and any(p["name"]=="core" for p in guide["parts"]):
        standing = standing_fit(guide,source)
    if standing is not None:
        guide = standing
    core,head,body,limbs = anchors(guide["parts"])
    scale = float(max(body[3:5])*1.09)
    center = np.array([body[0],body[1],0.])
    # Remove the old neutral-depth backing balls under the extremities.
    for i,part in enumerate(core):
        if part["name"]=="core":
            kept = []
            for s in part["solids"]:
                if any(np.linalg.norm(np.subtract(s[:2],end[:2])) < max(end[3:5])*1.33
                       for end in limbs.values()):
                    continue
                kept.append(s)
            if not kept:
                raise ValueError("Pose could not isolate a head and torso")
            core[i]=dict(part,solids=kept)
    joints={"head":head[:3],"spine":center,"neck":.52*center+.48*head[:3]}
    segments,shapes = [],[]
    def bone(a,b,r1,r2):
        segments.append(dict(start=a,end=b,radii=[r1*scale,r2*scale]))
    def solid(name,origin,radii,basis,power=2):
        anchor = end if name.endswith("_cuff") else side+"_"+kind
        shapes.append(dict(name=name,anchor=anchor,offset=(origin-joints[anchor]).tolist(),radii=list(radii),
                           axes=basis.tolist(),power=power))
    for (kind,near),s in limbs.items():
        arm = kind=="hand"
        side = "near" if near else "far"
        sign = 1 if s[0]>center[0] else -1
        root,mid,end = [side+"_"+k for k in
                        (("shoulder","elbow","wrist") if arm else ("hip","knee","ankle"))]
        base = center + scale*np.array([sign*(.69 if arm else .43),
                                         -.58 if arm else .28, .24 if near else -.28])
        tip = np.array([s[0],s[1],scale*((1.26 if near else -1.52) if arm else
                                         (1.48 if near else -1.46))])
        if standing is not None:
            base[2] = 0
            tip[2] = scale*(.18 if arm else .26)
        along = (tip-base)/np.linalg.norm(tip-base)
        radius = min(s[3:5])
        socket = tip-along*radius*.87
        distance = np.linalg.norm(socket-base)
        length = max(distance*.516,min(scale*(.82 if arm else .74),distance*.63))
        pole = np.array([sign*.72,.18 if arm else -.62,-1. if arm else 1.])
        if standing is not None:
            length = distance*.503
            pole = np.array([0.,0.,-1. if arm else 1.])
        bend = hinge(base,socket,length,pole)
        joints.update({root:base,mid:bend,end:socket,side+"_"+kind:tip})
        bone(root,mid,.39 if arm else .43,.32 if arm else .38)
        bone(mid,end,.32 if arm else .38,.285 if arm else .34)
        bone(end,side+"_"+kind,.27 if arm else .32,.24)
        angle = np.radians(s[6] if len(s)>6 else 0.)
        frame = axes([np.cos(angle),np.sin(angle),0])
        if arm:
            solid(side+"_palm",tip,[s[3]*.99,s[4],radius*1.09],frame)
            axis = axes(tip-socket)
            solid(side+"_cuff",socket-.26*radius*along,
                  [.26*radius,.82*radius,.82*radius],axis,2.6)
            # Knuckle lobes and a thumb curl around the distal end of a closed glove.
            for k in (-1,0,1):
                solid(side+"_knuckle",tip+radius*(.57*along+.44*k*axis[1]),
                      [.55*radius,.35*radius,.71*radius],axis)
            solid(side+"_thumb",tip+radius*(.62*axis[1]+.39*axis[2]),
                  [.58*radius,.46*radius,.50*radius],axis)
        else:
            if s[3]<s[4]:
                frame = axes(frame[1])
            major = max(s[3:5])
            # Roll the supporting plane toward the kick, retaining a rounded toe.
            outward = frame[1] if np.dot(frame[1],tip-base)>0 else -frame[1]
            outward = .8*outward+(.6 if near else -.6)*frame[2]
            if standing is not None:
                frame = np.eye(3)
                outward = frame[1]
            frame = np.array([frame[0],outward,np.cross(frame[0],outward)])
            solid(side+"_boot",tip,[major,radius*1.03,1.30*radius],frame,2.25)
            solid(side+"_sole",tip+.84*radius*outward,
                  [major*.95,radius*.25,1.14*radius],frame,2.7)
    pose = dict(stance="frontal" if standing is not None else "staggered",
                joints={k:v.tolist() for k,v in joints.items()},segments=segments,
                shapes=shapes,blend=scale*.07)
    posed = dict(guide,parts=core,pose=pose)
    if guide.get("rear_solids"):
        posed["rear_solids"] = [p for p in guide["rear_solids"] if p["name"] not in
                                ("sleeve","leg","hand","foot","boot","sole","cuff")]
        posed["back_marks"] = [m for m in guide.get("back_marks",[]) if m["name"]!="heel seam"]
    return posed


def primitives(pose):
    points = {k:np.asarray(v,dtype="f") for k,v in pose["joints"].items()}
    for spec in pose["segments"]:
        a,b = points[spec["start"]],points[spec["end"]]
        r = np.asarray(spec["radii"],dtype="f")
        if r.shape!=(2,) or min(r)<=0 or np.linalg.norm(b-a)<1.e-5:
            raise ValueError("Invalid bone length or radius")
        yield np.minimum(a,b)-max(r),np.maximum(a,b)+max(r),(a,b,r)
    for spec in pose["shapes"]:
        p,r,m = [np.asarray(spec[key],dtype="f") for key in ("offset","radii","axes")]
        p = p+points[spec["anchor"]]
        power = float(spec["power"])
        if (r.shape!=(3,) or min(r)<=0 or not 2<=power<=4 or m.shape!=(3,3)
                or not np.allclose(m@m.T,np.eye(3),atol=1.e-4)):
            raise ValueError("Invalid posed part frame or radii")
        extent = r@abs(m)
        yield p-extent,p+extent,(p,r,m,power)


def apply(field,x,y,depth,pose):
    """Evaluate the parts in independent local frames before the final smooth union."""
    from illustration import join
    blend = float(pose["blend"])
    for low,high,part in primitives(pose):
        i,j,k = [slice(*np.searchsorted(grid.ravel(),[lo-2*blend,hi+2*blend]))
                 for grid,lo,hi in zip((x,y,depth),low,high)]
        a = part[0]
        xyz = x[:,i,None]-a[0],y[j,:,None]-a[1],depth[k]-a[2]
        def dot(v):
            return sum(c*t for c,t in zip(v,xyz))
        if len(part)==3:
            _,b,r = part
            v = b-a
            t = np.clip(dot(v)/(v@v),0,1)
            value = r[0]+t*(r[1]-r[0])-np.sqrt(sum((d-c*t)**2 for d,c in zip(xyz,v)))
            smoothing = blend*1.65
        else:
            _,r,m,power = part
            value = min(r)*(1-sum(abs(dot(axis)/radius)**power for axis,radius in zip(m,r))**(1/power))
            smoothing = blend*.52
        join(field[j,i,k],value,smoothing)
