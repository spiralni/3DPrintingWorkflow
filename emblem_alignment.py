"""Bounded registration of a carved emblem to the source stroke perimeter."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.feature import canny

from illustration import read_art


def align_emblem(source, render, guide):
    _,subject = read_art(source)
    with Image.open(render) as im:
        rgba = np.asarray(im.convert("RGBA"))
    features = guide["restored"].copy()
    i = next(k for k,f in enumerate(features) if f["name"]=="lettering")
    strokes = np.zeros_like(subject)
    for row,left,right in features[i]["runs"]:
        strokes[row,left:right] = True
    y,x = np.nonzero(subject)
    v,u = np.nonzero(rgba[:,:,3]>=128)
    scale = (np.ptp(u)+1)/(np.ptp(x)+1)
    rows,cols = np.nonzero(strokes & ~ndi.binary_erosion(strokes))
    rows = (rows-(y.min()+y.max())/2)*scale+(v.min()+v.max())/2
    cols = (cols-(x.min()+x.max())/2)*scale+(u.min()+u.max())/2
    edges = canny(rgba[:,:,:3].mean(2)/255,1.35,.06,.14)
    distance = ndi.distance_transform_edt(~edges)
    # Fit the apparent rim, which can shift relative to the carved center under
    # directional lighting. No change to the reference mask or scoring camera.
    radius = max(1,round(rgba.shape[0]*.006))
    def cost(dx,dy):
        d = ndi.map_coordinates(distance,(rows-dy,cols-dx),order=1,mode="nearest")
        return np.minimum(d,2*radius).mean()+.02*np.hypot(dx,dy)
    r = range(-radius,radius+1)
    loss,dx,dy = min((cost(dx,dy),dx,dy) for dx in r for dy in r)
    if cost(0,0)-loss < .05:
        return None
    features[i] = dict(features[i],offset=[round(dx/scale,3),round(dy/scale,3)])
    return dict(guide,restored=features)
