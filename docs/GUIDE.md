# Guide

## 1. Install

1. Unzip the package. Keep the files of the folder `Functional Pressure Analyzer` together.
2. Open ArcGIS Pro and your project.
3. On the **Insert** tab, press **Toolbox**, then **Add Toolbox**. You can also right-click **Toolboxes** in the **Catalog** pane.
4. Pick `FunctionalPressureAnalyzer.pyt` and press **OK**.
5. In the **Catalog** pane, open **Toolboxes**. The tool is there.

![The tool in the Catalog pane](images/guide_toolbox.png)

Nothing else is installed. To remove the tool, right-click the toolbox, choose **Remove** and delete the folder.

## 2. Run

1. Double-click **Analyze Functional Pressure**.
2. Choose your **land use layer**. If you select some pieces of land first, the tool uses only those.
3. Press **Run**.

![The tool with the layer chosen](images/guide_form.png)

That is all. The tool finds the buildings and their heights by itself. The bar shows each step, and how many minutes a long one still takes. You can press **Cancel** at any time, and nothing is left behind.

### If you have a buildings layer

Choose it under **Buildings layer, if you have one**. The tool then uses your outlines and does not draw its own. It finds the field with the heights or the floors. Where a building has no height, the tool measures it in the satellite images. To change the field or its unit, open **Heights in your buildings layer**.

| Layer | Pieces of land | Buildings drawn | Time |
| --- | ---: | ---: | ---: |
| San Francisco (sample) | 154,475 | 161,625 | 14 minutes |
| Washington DC | 132,202 | 163,667 | 18 minutes |

Measured on one laptop with an NVIDIA graphics card and good internet. Most of the time goes into looking at the satellite images and drawing the buildings. The tool uses the graphics card of your computer when it has one, and nothing has to be installed for that. Without one it takes longer.

## 3. Read the results

The tool adds a group of layers to the map and opens the report.

![The results on the map, and the figures of the main zone](images/guide_results.png)

| Layer | What it shows |
| --- | --- |
| Zone borders | The borders of the zones, above everything else, so that you always see them. |
| All buildings: use, height and jobs | Every building of the city, with or without jobs. From far away they are a quiet trace on the heat map. Zoom in, and buildings with jobs get the colour of their use, homes and others are grey. The legend shows these colours too when you are zoomed in. Closer still, each one shows its jobs and its height. Click a building for all its figures. |
| Functional pressure zones | The busiest places. Click a zone to see its jobs, area and main uses. When you are zoomed in, click between the buildings. |
| Job heat map (jobs per hectare) | The darker the colour, the more jobs. When you zoom in, it makes room for the buildings. |
| More detail | The pressure index, one heat map for each use, and how each land use was read. |

### The city in 3D

The tool also adds a map called **City in 3D** to your project, with the date and time of the run in its name. Open the **Catalog** pane, then **Maps**, and double-click it. Every building stands there with its height and the colour of its use. The first time, a big city needs a few minutes until all its buildings are there. To fly to a zone, open **Bookmarks** on the **Map** tab and choose it.

![The centre of San Francisco in the 3D map](images/city_3d.jpg)

Golden walls stand on the borders of the zones. Around a specialised zone they are light blue.

### Three kinds of zones

- **Primary:** has at least half the jobs of the busiest zone.
- **Secondary:** the other busy zones.
- **Specialised:** as dense as the others, but with one or two uses only, such as a hospital or an industrial area.

### Check before you use a zone

- **Building data quality.** *High* means most jobs are in buildings with a recorded height or number of floors. *Low* means the tool had to use usual heights, or found few buildings.
- **Worth checking in your layer.** The report lists land that your layer calls empty or open, but where large buildings stand. Their jobs are not counted, so correct the use of this land if it is out of date, and run again.
- **What if?** The report shows how the zones change with other settings. A zone that stays in every case is a safer result.

### Files

| File | What is in it |
| --- | --- |
| `Report.html` | The report, in one file |
| `Results.gdb/Buildings` | All buildings |
| `Results.gdb/Pressure_Zones` | The zones |
| `Results.gdb/Zone_Borders` | The borders of the zones as lines, for the map |
| `Results.gdb/Land_Use_Jobs` | How each piece of land was read, and its jobs |
| `Results.gdb`, tables | Jobs by use, how each name was read, the tests, and all settings of the run |
| `Rasters` | The heat maps and the pressure index, as GeoTIFF |
| `Functional Pressure.lyrx` | All layers with their colours, to add to another map |
| `City in 3D.mapx` | The 3D map, to add to another project with **Import Map** |

Every run makes a new folder, so older results are never replaced.

## 4. Options

You can skip these.

| Option | What it does |
| --- | --- |
| Land use field | The tool finds it. Change it if it is not the right one. |
| How each land use is read | One line for each name in your layer. Change *Read as* where the tool is wrong. Names it does not know come first. |
| Busiest part of the city to mark as zones | 10% at first. A smaller number gives smaller zones. This is a choice, not a standard. |
| Total jobs, if you know the number | All jobs are scaled to this total. The zones stay where they are. |
| Folder for the results | The folder of your project at first. |
| Open the report at the end | On or off. |

## 5. When something goes wrong

| Message | What to do |
| --- | --- |
| This layer has no coordinate system | Run the tool **Define Projection** on the layer. |
| The tool did not find land use names in this layer | Open Options and choose the field. |
| Not known, so left out: ... | Open Options and set *Read as* if these uses have jobs. |
| ... pieces of land are copies of others | Only a notice. The same land is in the layer twice, and the tool counts it once. |
| The buildings could not be read | Check the internet connection and run again. |
| Your buildings and your land use are not in the same place | One of the two layers has the wrong coordinate system. |
| No height was found in this layer | Only a notice. The tool measures the heights. If your buildings layer has a height field, choose it. |
| Your layer leaves out whole neighbourhoods | Only a notice. The tool draws the buildings there, but it can count jobs only on land with a use. |
| The building map cannot be read now | Only a notice. The tool draws all buildings from the satellite images. |
| The satellite images cannot be read now | Only a notice. The tool goes on with the building map and usual heights. |
| No buildings were found on the land with jobs | Check that the layer lies in the right place on the map. |

If the toolbox has a red mark in the Catalog pane, the folders `fpa` and `data` are not beside the `.pyt` file. Unzip the package again.
