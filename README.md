# Functional Pressure Analyzer

A tool for ArcGIS Pro. You give it one land use layer. It draws every building of the city, finds the heights, estimates the jobs in each building, and shows where jobs press most on the city.

![Job heat map and pressure zones of San Francisco](docs/images/result_map.png)

**Version 2.0.1.** [Download the tool with the San Francisco sample](https://eyadban7-png.github.io/functional-pressure-analyzer/). Free to use when you name the author. Selling it or publishing it again needs permission: see the [licence](LICENSE.md).

Made by **Eyad Bandar Alsulami** · إياد بندر السلمي · [LinkedIn](https://www.linkedin.com/in/eyad-alsulami-782717363)

## What you give

One polygon layer that says how each piece of land is used. The names can be in any language: *Retail*, *تجاري*, *Commerce de détail*, *商业用地*. The tool finds the right field and reads the names by itself.

If you have your own layer of buildings with heights, you can add it. You do not need one: without it, the tool draws and measures the buildings itself.

## What you get

1. **Functional pressure zones.** The busiest places of the city, on top of a heat map of jobs.
2. **All buildings of the city**, with or without jobs. Each one has its use, height, floors and jobs.

![Buildings in the centre of San Francisco, with the jobs and the height of each](docs/images/buildings.png)

*The buildings of the centre of San Francisco. Blue: offices. Orange: shops and food. Pink: hotels. Dark red: health. Dark blue-green: community services. Grey: homes and others without jobs.*

The same result also comes as a 3D map, with every building at its height.

![The centre of San Francisco in the 3D map](docs/images/city_3d.jpg)

*The same city in 3D, inside ArcGIS Pro. The golden walls are the borders of the pressure zones.*

A short report opens at the end.

## Start

1. Unzip the folder anywhere on your computer.
2. In ArcGIS Pro, open the **Insert** tab. Press **Toolbox**, then **Add Toolbox**, and pick `FunctionalPressureAnalyzer.pyt`.
3. Open **Analyze Functional Pressure**.
4. Choose your land use layer.
5. Press **Run**.

To try it first, add `Sample data/San Francisco land use.lyrx` to your map. The whole city takes about 14 minutes. The [guide](docs/GUIDE.md) shows every step.

## It stays up to date

No building is stored in the tool. Every run reads the newest satellite images and the newest building map. A new image comes about every 5 days, and the map changes every month. When a building goes up, grows or comes down, the tool shows it as soon as the images or the map do. It also looks at images from six years ago, so districts that were pulled down since then are left out, even when the map still has them. A small change, such as one more floor, has to wait for the map.

## What it needs

- ArcGIS Pro. It was tested on version 3.0 with an Advanced licence. It needs no extension, and Esri lists every tool it uses as part of the Basic licence. Newer versions were not tested.
- An internet connection. It needs no account and no key.

## How far to trust it

- **The jobs are estimates, not a count.** In two American cities the tool gave about twice the counted jobs. If you know the real total, enter it under Options.
- **The zones are better than the totals.** They cover about 10% of each city and hold 66.5% and 73.8% of its counted jobs.
- **The outlines are drawn, not surveyed.** Where people drew a building on the map, its outline is usually good. Elsewhere the tool draws it from its lot and the satellite images, and it can be some metres off.
- **The zones are not official borders**, and they do not prove that the streets are crowded.

Read more: [how it works](docs/METHOD.md) and [how it was tested](docs/VALIDATION.md). The source code also holds the tests and the program that trained the building model.

## Credits

Buildings come from Overture Maps, from outlines by Google and Microsoft, and from Copernicus Sentinel-2 satellite images. They ask for credit when you share a result: see [data and credits](NOTICE.md). The people and AI tools behind this work are in [who did what](CONTRIBUTORS.md).
