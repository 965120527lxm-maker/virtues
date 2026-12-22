import xml.etree.ElementTree as ET
import tifffile

path = "./xe_human_kidney_data/raw/morphology_focus/ch0000_dapi.ome.tif"
with tifffile.TiffFile(path) as tif:
    root = ET.fromstring(tif.ome_metadata)
    names = [
        elem.attrib.get("Name")
        for elem in root.iter()
        if elem.tag.rsplit("}", 1)[-1] == "Channel"
    ]
print("all:", list(enumerate(names)))
print("\nskipped 1..7:\n", names[1:8],"\n")
print("used:", [names[i] for i in [0, *range(8, 35)]])
