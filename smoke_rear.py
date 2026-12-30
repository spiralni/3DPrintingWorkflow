"""Offline regression tests for the rear planner and the back-only volume union."""
import json
from unittest.mock import patch

import numpy as np

from illustration import attach_rear
from rear_geometry import prepare


def main():
    y,x = np.ogrid[:120,:100]
    masks = {"0-head": (x-50)**2+(y-42)**2<30**2,
             "1-body": (x-52)**2+(y-84)**2<22**2,
             "2-cap": (x-52)**2+(y-26)**2<15**2,
             "3-near": (x-80)**2+(y-72)**2<12**2}
    style = dict(headwear="cap",hair="short",outerwear="overalls",pocket="none",
                 hands="gloves",feet="boots")
    guide = dict(parts=[dict(name=k) for k in masks],back_marks=[])
    with patch("local_vision.segment",return_value=masks), patch("rear_geometry.front_plan",
            return_value=dict(matched={"right_hand":"3"})), patch("rear_geometry.plan",
            return_value=(style,dict(cached=True))):
        rear,info = prepare("unused",guide)
    assert "rear_solids" not in guide and not guide["back_marks"]
    assert {"crown","locks","cuff"} <= {s["name"] for s in rear["rear_solids"]}
    assert any(m["name"]=="strap" for m in rear["back_marks"])
    assert info["masks"]==4 and json.dumps(rear,allow_nan=False)
    z = np.arange(-22,32,dtype="f")
    base = (1-((x-50)/41)**2-((y-60)/53)**2)[:,:,None]-(z/18)**2
    result,depth = attach_rear(base.copy(),z,rear["rear_solids"],x,y,1,120)
    assert np.array_equal(result[:,:,depth>=0],base[:,:,z>=0])
    assert np.array_equal(result.max(2)>0,base.max(2)>0)
    assert (result>0).sum() > (base>0).sum()
    print('{"rear_smoke":"PASS"}')


if __name__=="__main__":
    main()
