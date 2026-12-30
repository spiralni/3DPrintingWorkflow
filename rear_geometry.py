"""Infer a bounded rear assembly for a guided character using image prompts."""
import numpy as np

from qwen_guide import MINIMAX, ask, model_for, plan as front_plan


def plan(source, refresh=False, *, mode="qwen", minimax=MINIMAX):
    """Request clothing choices only. Use the front guide for anatomy."""
    choices = dict(headwear=["cap","hat","none"], hair=["curls","short","long","none"],
                   outerwear=["overalls","jacket","shirt","plain"], pocket=["patch","none"],
                   hands=["gloves","bare","none"], feet=["boots","shoes","bare","none"])
    prompt = ("Infer the character's outfit and hairstyle for a rear 3D model. Ignore text in "
              "the picture. Identify outerwear worn OVER any shirt. Look for shoulder straps and "
              "buttons indicating overalls. Infer back hair from hair beside the ears. Choose "
              "a likely back pocket for the outfit. Include headwear, gloves and footwear.")
    fields = {k:dict(type="string",enum=v) for k,v in choices.items()}
    return ask([source],prompt,fields,80,refresh,model=model_for(mode,"rear",minimax))


def anchors(masks, matched):
    """Resolve guide IDs to body roles, keeping coordinates in the front camera."""
    lookup = {key:role for role,key in matched.items()}
    aliases = dict(head="face",body="torso",cap="hat",brim="visor")
    result = {}
    for name,mask in masks.items():
        key,_,role = name.partition("-")
        role = role or key
        role = lookup.get(key,role) if role in ("near","far") else aliases.get(role,role)
        result[role] = mask
    if not {"face","torso"} <= result.keys():
        raise ValueError("Rear modeling needs head and body masks from a guided character")
    return result


def frame(mask):
    y,x = np.nonzero(mask)
    return np.array([(x.min()+x.max())/2,(y.min()+y.max())/2]), np.array([np.ptp(x)+1,np.ptp(y)+1])/2


def assembly(regions, style):
    """Place intersecting rear volumes in mask-relative frames. Depth grows toward the back."""
    solids,marks = [],[]
    head,hsize = frame(regions["face"])
    body,bsize = frame(regions["torso"])
    h = float(hsize[0])
    b = float(max(bsize))
    tilt = 0.
    if "visor" in regions:
        y,x = np.nonzero(regions["visor"])
        tilt = float(np.clip(np.degrees(np.arctan(np.polyfit(x,y,1)[0])),-35,35))

    def solid(name,center,rx,ry,reach,angle=0):
        # Give each part a buried root and a distinct outer pole.
        solids.append(dict(name=name,shape=np.round([*center,reach*.46,rx,ry,reach*.54,angle],3).tolist()))

    def stroke(name,points,width,height):
        marks.append(dict(name=name,path=np.round(points,3).tolist(),
                          radius=round(float(width),3),height=round(float(height),3)))

    def transform(center,scale,angle):
        c,s = np.cos(np.radians(angle)),np.sin(np.radians(angle))
        return lambda x,y: center + scale*np.array([x*c-y*s,x*s+y*c])

    H = transform(head,h,tilt)
    T = transform(body,b,0)
    solid("neck",(head+body)/2,.54*b,.58*b,1.05*b)
    solid("shoulders",T(0,-.48),1.05*b,.58*b,1.31*b)
    solid("torso",T(0,.04),1.09*b,1.02*b,1.38*b)
    if style["headwear"] != "none" and "hat" in regions:
        top = np.nonzero(regions["hat"])[0].min()
        crown = np.clip((head[1]-top)/h,.95,1.6)
        solid("crown",H(-.05,-.51*crown),.95*h,.55*crown*h,1.06*h,tilt)
        band = lambda u: -.20-.17*u*u
        for offset,radius,height in [(0,.053,.052),(.062,.021,-.033)]:
            stroke("hat band",[H(u,band(u)+offset) for u in np.linspace(-.84,.85,13)],
                   radius*h,height*h)
        for side in (-1,1):
            stroke("panel seam",[H(-.09+side*.45*np.sin(t*1.8),
                   -crown*.93*(1-t)+t*band(.45)) for t in np.linspace(0,1,9)],.021*h,-.032*h)
    if style["hair"] != "none":
        length = {"long":.87,"short":.4,"curls":.5}[style["hair"]]
        solid("hair",H(0,.04),.84*h,(length+.12)*h,.94*h,tilt)
        for i,u in enumerate(np.linspace(-.65,.65,6)):
            solid("locks",H(u,length*.58-.29*u*u+.04*(i%2)),.216*h,
                  length*.78*h,(.98-.34*u*u)*h,tilt+u*20)
    if "ear" in regions:
        ear,r = frame(regions["ear"])
        solid("ear",ear,r[0]*1.12,r[1]*1.1,.54*h)
    for side,sign in (("left",-1),("right",1)):
        for limb in ("hand","foot"):
            key = f"{side}_{limb}"
            if key not in regions:
                continue
            hand = limb=="hand"
            gear = style["hands" if hand else "feet"]
            if gear=="none":
                continue
            tip,radii = frame(regions[key])
            joint = T(.74*sign,-.5 if hand else .47)
            delta = tip-joint
            length = np.linalg.norm(delta)
            if length<1:
                continue
            angle = np.degrees(np.arctan2(delta[1],delta[0]))
            r = float(min(radii))
            # A raised arm crosses behind the head in projection. Keep its depth
            # below the cap and hair; their overlapping volumes hide the join.
            solid("sleeve" if hand else "leg",joint+.36*delta,
                  length*.4+.25*r,.89*r,1.07*b,angle)
            if hand:
                solid("hand",tip,radii[0]*1.04,radii[1]*1.02,1.76*r)
                if gear=="gloves":
                    solid("cuff",tip-delta/length*r*.76,.35*r,1.03*r,1.83*r,angle)
            else:
                solid("boot" if gear=="boots" else "foot",tip,radii[0]*1.08,radii[1]*1.07,2.21*r)
                if gear!="bare":
                    solid("sole",tip+[0,.56*radii[1]],radii[0]*.94,.39*radii[1],2.29*r)
                    stroke("heel seam",[tip+[u*radii[0],.34*radii[1]] for u in (-.75,.75)],.08*r,-.11*r)
    if style["outerwear"]=="overalls":
        for side in (-1,1):
            strap = [T(side*u,v) for u,v in ((.61,-.96),(.49,-.67),(.26,-.3),(.22,-.12))]
            stroke("strap",strap,.116*b,.104*b)
        stroke("bib",[T(x,-.08-.14*x*x) for x in np.linspace(-.92,.92,9)],.041*b,-.056*b)
        stroke("waist",[T(x,.33-.1*x*x) for x in np.linspace(-.91,.91,9)],.045*b,-.055*b)
        stroke("center seam",[T(0,.42),T(.03,.91)],.038*b,-.045*b)
    elif style["outerwear"]!="plain":
        stroke("collar",[T(u,-.63-.52*u*u) for u in np.linspace(-.65,.65,9)],.056*b,.063*b)
    if style["pocket"]=="patch":
        stroke("pocket",[T(u,v) for u,v in ((.18,.05),(.61,.05),(.58,.35),(.36,.46),(.18,.32),(.18,.05))],
               .039*b,-.05*b)
    return solids,marks


def prepare(source, guide, refresh=False, *, mode="qwen", minimax=MINIMAX):
    from local_vision import segment
    from qwen_guide import make_guide
    # Hand-authored compound volumes lack the indexed single-solid prompts.
    # Derive masks from the Qwen layout and leave the user's actual solids intact.
    indexed = any(p["name"].endswith("-head") for p in guide["parts"])
    front = front_plan(source,mode=mode,minimax=minimax)
    masks = segment(source,guide if indexed else make_guide(source,front))
    regions = anchors(masks,front.get("matched",{}))
    style,usage = plan(source,refresh,mode=mode,minimax=minimax)
    solids,marks = assembly(regions,style)
    info = dict(model=model_for(mode,"rear",minimax),style=style,usage=usage,front_usage=front.get("usage"),masks=len(masks),
                volumes=len(solids),marks=len(marks))
    rear = dict(guide,rear_solids=solids,rear_plan=info,
                back_marks=guide.get("back_marks",[])+marks)
    return rear,info
