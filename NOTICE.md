# Data and credits

## This tool

© 2026 Eyad Bandar Alsulami. Free to use when you name the author. Selling it or publishing it again needs permission. The full text is in the [licence](LICENSE.md).

## Data the tool reads at every run

| Data | Licence | What it asks of you |
| --- | --- | --- |
| Buildings from [Overture Maps Foundation](https://docs.overturemaps.org/attribution/), which include OpenStreetMap data | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) | Give credit. If you publish a data set made from it, such as the `Buildings` layer, publish it under ODbL too. |
| Outlines from [Google Open Buildings](https://sites.research.google/gr/open-buildings/) and [Microsoft Global ML Building Footprints](https://github.com/microsoft/GlobalMLBuildingFootprints), [joined by VIDA](https://source.coop/vida/google-microsoft-osm-open-buildings) for Source Cooperative. The tool uses them where the first map has nothing. | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) | Give credit, as above. |
| [Copernicus Sentinel-2](https://sentinels.copernicus.eu/web/sentinel/terms-conditions) images, read from the open archive on Amazon Web Services, or from the one of Microsoft when the first does not answer | Free and open | Give credit. |

Credit line for a map or report:

> Buildings: © OpenStreetMap contributors, Overture Maps Foundation, Google, Microsoft. Contains modified Copernicus Sentinel data [year of the images]. Jobs are estimates.

This is a plain summary, not legal advice. Read the licences before you publish.

## Models inside the tool

- The **building model** (`data/buildings.npz`) was trained for this tool with Sentinel-2 images, with outlines and heights from Overture Maps, and with outlines from Google and Microsoft where Overture Maps has none. Those outlines are under the ODbL 1.0 (© OpenStreetMap contributors, Overture Maps Foundation, Google, Microsoft). As far as the ODbL applies to this file, the file is available under the ODbL 1.0.
- The **word model** (`data/words.npz`) was trained for this tool with names from the OpenStreetMap iD tagging schema (ISC licence), names from Wikidata (CC0), and a list of planning words written for this tool. The names in `data/names.txt` come from that list, which also holds names met in public land use layers, from the lists used in the tests, and from the same two open sources.

## Sample data

`San_Francisco.gdb` comes from [San Francisco Land Use 2023](https://data.sf.gov/d/fdfd-xptc), City and County of San Francisco Planning Department, released to the public domain. It keeps the outline, the number and the land use code of each piece of land. The fields `USE_EN` and `USE_AR` are simple names added for this sample. They are not the words of the city. The colours of `San Francisco land use.lyrx` were chosen for this sample.

## Data used only for the tests

The tool does not read these data, and they are not in this package. The page on tests names what was compared.

- Counted jobs: [LODES 8](https://lehd.ces.census.gov/data/), US Census Bureau.
- Laser surveys of San Francisco (2023) and Phoenix (2020): [3D Elevation Program](https://registry.opendata.aws/usgs-lidar/), U.S. Geological Survey.
- Aerial photos of San Francisco and Washington DC, up to 2025: [National Agriculture Imagery Program](https://planetarycomputer.microsoft.com/dataset/naip), U.S. Department of Agriculture (public domain).
- World data sets of building heights: [WSF 3D](https://geoservice.dlr.de/web/maps/eoc:wsf3d) of DLR (CC BY 4.0), and Building density and height 2023 of the Microsoft AI for Good Lab (CDLA-Permissive-2.0).
- Existing Land Use, [Open Data DC](https://opendata.dc.gov/) (CC BY 4.0).
- *Reale Nutzung 2024*, [Geoportal Berlin](https://gdi.berlin.de/) (Data licence Germany, Zero, version 2.0).
- Lists of words and kinds of places, to look for reading mistakes: [FrequencyWords](https://github.com/hermitdave/FrequencyWords) (CC BY-SA 4.0) and the categories of [Overture Maps](https://github.com/OvertureMaps/schema) places (CC BY 4.0).
- Land use names in the tables of public layers on [ArcGIS Online](https://www.arcgis.com/). No layer was kept.

## Published figures

- *Employment Density Guide*, 3rd edition, Homes and Communities Agency, November 2015.
- *Commercial Buildings Energy Consumption Survey (CBECS) 2018*, Table B1, US Energy Information Administration.

## Software

The tool runs inside ArcGIS Pro and uses only Python libraries that come with it: NumPy, SciPy, Matplotlib and Requests. None of them is in this package. ArcGIS Pro is a product of Esri. This tool is not made, checked or supported by Esri, Overture Maps, the European Union, ESA or the City of San Francisco.
