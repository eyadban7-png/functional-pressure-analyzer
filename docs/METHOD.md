# How it works

Version 1.0.2. The figures below can be changed in the files of the folder `data`.

## The steps

### 1. Read the land use

**The field.** The tool reads a sample of every text field and takes the one whose names are land uses. A field title such as *Land use* or *Uso del suelo* helps. Fields of districts, owners or sources are passed over. If a field holds codes, the tool takes the names from the domain or the subtypes of the layer.

**The names.** First the tool looks in its own list of about 16,000 names: planning words, everyday words for every use and for homes, detailed activities such as *Car repair* or *Pharmacy*, and the classes of laws, national standards and city plans. Most are in 85 languages, and about 1,800 clear names from open sources add more. Words that say nothing about the use, such as *zone*, *building* or *land for*, are passed over in more than 40 languages, so *Zona de oficinas* is offices. Then it uses clear rules for English and Arabic words and for common codes. The rules look for the word that decides: a *school forest* is a forest, and a *medical school* is a school. Other names go to a small word model that learned about 295,000 names of places and uses in 495 languages and variants. Each name becomes one of 12 uses with jobs, a mix of them, or a use without jobs, such as homes, parks and roads.

- **A detail decides.** *Public use - primary school* is read as education.
- **A code beside a name is passed over**, as in *B-1 Community business*. A code alone, such as *R1*, means something else in every city, so the tool does not guess.
- **What says nothing is left out** and listed for you, such as *Zone 3* or *Other*. So is a name when the model is less than half sure.

Mixed uses are split by floor. *Shops below, homes above* counts jobs on the ground floor only. *Shops below, offices above* counts shops on the ground floor and offices on the rest. A city centre or a main business street, such as *Downtown* or *Centro urbano*, is read as shops below and offices above. An old town or a high street is read as shops below and homes above.

### 2. Draw the buildings

The tool reads the newest edition of the Overture building map for your area. This open map is made from OpenStreetMap, Esri Community Maps, Microsoft and Google buildings, and a new edition comes out every month. Many buildings in it have a recorded height or number of floors.

### 3. Look at the newest satellite images

The tool then reads Sentinel-2 images of your area: the three newest clear ones, and one from each of the three seasons before. It does not use images where the sun is lower than 10 degrees, because long shadows then hide the buildings. Its own building model, a small neural network, reads them and does four things:

- **It measures heights.** Taller buildings have longer shadows, and shadows change with the season. This gives a height to every building that has none on the map.
- **It draws missing buildings** that stand on land with jobs but are not on the map. It draws only what the newest images and the images of the last year both show clearly, from 200 m² up. Places that are green in any season, and dark gaps between towers, are not drawn.
- **It finds buildings that grew.** The map may still have the height of an older, lower building. The tool uses the new height when a building of 600 m² or more is measured more than 1.6 times as high as the map says, plus 6 m, and nothing within 80 m is as tall.
- **It leaves out buildings that are gone.** A building is left out when its place is now flat, bare ground. It is also left out when images from six years ago show a building and the newest ones do not, and the place itself has changed or no image of the last year shows anything there. A building in the deep shadow of a tower stays, because the images cannot tell. When the sun stands lower than 20 degrees, a building that the images of other seasons show stays too.

One image pixel is 10 m wide, and the model answers on a grid of 2.5 m. It was trained for this tool with images of 140 city areas of 10 × 10 km on six continents. Six other areas, in San Francisco, Washington DC, Phoenix, Valencia, Jeddah and Riyadh, were kept out of the training, so they could be used as a fair test. Another part of Jeddah and of Riyadh was used for the training.

### 4. Give every building its use

A building takes the use of the land it stands on. A building on several pieces of land is divided between them by area. A part less than 3 m wide only shows that the two maps do not fit exactly, so its area goes to the other land under the building. When that is one piece of land, the layer shows the whole outline. Land that is in the layer twice counts once.

### 5. Count floors and jobs

The number of floors comes from the first of these that is known:

1. the number of floors on the building map, unless the building grew since
2. the height on the building map, unless the building grew since
3. the height measured in the satellite images
4. the usual height for this use

Warehouses, industry and places of worship count as one floor, and leisure as two at most, unless the floors are recorded. An office or government building of 20,000 m² or more with only one or two floors is a hall. It gets the floor area per job of *Transport and utilities*.

> **Jobs** = footprint × floors × usable share ÷ floor area for one job

| Use | Floor area for one job (m²) | Measured as |
| --- | ---: | --- |
| Offices | 12 | NIA |
| Shops and food | 17.5 | NIA |
| Hotels | 67.5 | GIA |
| Factories and workshops | 36 | GIA |
| Warehouses and ports | 77 | GEA |
| Culture, sport and leisure | 100 | GIA |
| Government | 12 | NIA |
| Education | 39.7 * | GEA |
| Health | 18.2 * | GEA |
| Places of worship | 80.2 * | GEA |
| Community services | 62.9 * | GEA |
| Transport and utilities | 41.1 * | GEA |

GEA is the outer size of a building, GIA the size inside the walls (95% of GEA), and NIA the usable part (82.5% of GIA, 90% for shops).

The figures come from the *Employment Density Guide* of the Homes and Communities Agency (UK, 2015). It gives a range for shops (15 to 20), leisure (30 to 300) and hotels (1 job for 1 to 5 beds), and the tool uses a value inside each range. The guide has no figure for the uses marked *. For these the tool takes the ratio to offices in the US survey CBECS 2018 and applies it to the office figure of the guide.

### 6. Make the heat map

The jobs of every building are spread over a radius with the same curve as the *Kernel Density* tool of ArcGIS. The radius is 400 m, about 5 minutes on foot, for layers up to 150 km², and 800 m for larger ones.

### 7. Find the pressure zones

1. For each use, every place gets a rank from 0 to 100 by its job density.
2. The **pressure index** is the average of these ranks. A use with more jobs counts more. An index of 80 is a rank. It does not mean 80% of anything.
3. The highest 10% of the index becomes zones. Very small ones are dropped (6 ha with the radius of 400 m, 25 ha with 800 m).
4. A zone with at least half the jobs of the busiest zone is **primary**. The others are **secondary**.
5. Places that are as dense as these zones but have one or two uses only are added as **specialised**.

### 8. Test the zones

The tool draws the zones again with 5, 15 and 20% instead of 10%, with a smaller and a larger radius, and with equal weights. The report shows how much stays the same.

## When a source does not answer

No source is needed alone, so the tool can go on working for years:

| What fails | What the tool does |
| --- | --- |
| The list of building map editions | It reads the newest edition from the public store of the map. |
| The whole building map | It draws all buildings from the satellite images. |
| The image archive on Amazon Web Services, or its newest image is older than 30 days | It reads the same images from the archive of Microsoft. |
| Both image archives | It goes on with the building map and the usual heights. |
| Map and images | It stops and says so. |

The report says which sources were used.

## Why not the 3D buildings of Esri?

Esri has a world layer of 3D buildings, and ArcGIS Pro can show it. The [terms of Esri](https://www.esri.com/content/dam/arcgisonline/docs/tou_summary.pdf) do not allow a tool to download its content and work with it. So this tool reads the open building map, which also holds the buildings that cities give to Esri Community Maps, and measures the rest itself.

## Limits

- **Jobs are estimates.** They are not a census. The figures for floor area come from the UK and the USA.
- **Empty buildings look full.** The tool cannot see empty shops or a wrong land use name.
- **Heights from images are not exact.** A typical building is off by 1 to 4 m, and very tall towers come out too low. Small buildings close together look like one.
- **A change shows late.** It shows when a clear new image exists or when the building map is updated: after days in dry places, after weeks in cloudy ones. In the far north, the newest image used in winter can be from autumn. A small change, such as one more floor, cannot be seen in the images. It shows only when the map is updated.
- **The building map is not complete everywhere.** The report shows for how much of the job land a building was found.
- **Zones are not official borders** of a city centre, and they do not measure traffic.
- **The 10% is a choice.** Other limits give other zones, and the report shows them.
- **Jobs outside buildings are missing**, such as street markets, building sites and drivers.

## Sources

| Data | Used for | Licence |
| --- | --- | --- |
| [Overture Maps](https://docs.overturemaps.org/), buildings, newest edition at every run | Outlines, floors, heights | ODbL 1.0 |
| [Copernicus Sentinel-2](https://registry.opendata.aws/sentinel-2-l2a-cogs/), newest images at every run | Heights, new and removed buildings | Free and open, credit needed |
| *Employment Density Guide*, 3rd edition, Homes and Communities Agency, November 2015 | Floor area for one job | Figures cited |
| *Commercial Buildings Energy Consumption Survey* (CBECS) 2018, Table B1, US Energy Information Administration | Floor area for one job | US public data |
| [OpenStreetMap iD tagging schema](https://github.com/openstreetmap/id-tagging-schema) and [Wikidata](https://www.wikidata.org/) | Teaching the word model, and some of the names it knows by heart | ISC, CC0 |
