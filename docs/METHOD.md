# How it works

Version 2.0.0. The figures below can be changed in the files of the folder `data`.

## The steps

### 1. Read the land use

**The field.** The tool reads a sample of every text field and takes the one whose names are land uses. A field title such as *Land use* or *Uso del suelo* helps. Fields of districts, owners or sources are passed over. If a field holds codes, the tool takes the names from the domain or the subtypes of the layer.

**The names.** First the tool looks in its own list of about 16,000 names: planning words, everyday words for every use and for homes, detailed activities such as *Car repair* or *Pharmacy*, and the classes of laws, national standards and city plans. Most are in 85 languages, and about 1,800 clear names from open sources add more. Words that say nothing about the use, such as *zone*, *building* or *land for*, are passed over in more than 40 languages, so *Zona de oficinas* is offices. Then it uses clear rules for English and Arabic words and for common codes. The rules look for the word that decides: a *school forest* is a forest, and a *medical school* is a school. Other names go to a small word model that learned about 295,000 names of places and uses in 495 languages and variants. Each name becomes one of 12 uses with jobs, a mix of them, or a use without jobs, such as homes, parks and roads.

- **A detail decides.** *Public use - primary school* is read as education.
- **A code beside a name is passed over**, as in *B-1 Community business*. A code alone, such as *R1*, means something else in every city, so the tool does not guess.
- **What says nothing is left out** and listed for you, such as *Zone 3* or *Other*. So is a name when the model is less than half sure.

Mixed uses are split by floor. *Shops below, homes above* counts jobs on the ground floor only. *Shops below, offices above* counts shops on the ground floor and offices on the rest. A city centre or a main business street, such as *Downtown* or *Centro urbano*, is read as shops below and offices above. An old town or a high street is read as shops below and homes above.

### 2. Read the building maps

If you give your own buildings layer, the tool uses it. It then reads the satellite images only when buildings have no height, and goes on with step 5.

Without it, the tool draws the whole city itself. The city is all your land and the gaps in it, such as streets and blocks that are not in your layer. When many buildings stand in such gaps, your layer leaves out whole neighbourhoods. Then the tool also draws those at its edge, as long as the buildings stand less than 200 m apart. No map has every building, so the tool starts with two:

- **The newest edition of the Overture building map.** This open map is made from OpenStreetMap, Esri Community Maps, Microsoft and Google buildings, and a new edition comes out every month. Many buildings in it have a recorded height or number of floors.
- **A second map, with outlines by Google and Microsoft.** In some cities the first map lacks whole neighbourhoods. The second one does not change any more, so it only fills places where the first shows nothing. Google was less sure of some of its outlines, and the tool uses these only where the satellite images show a roof.

### 3. Look at the newest satellite images

The tool then reads Sentinel-2 images of your area: the three newest clear ones, one from each of the three seasons before, and one from six years ago. It does not use images where the sun is lower than 10 degrees, because long shadows then hide the buildings.

Its own building model, a small neural network, looks at the images of the last year together. For every square of 2.5 m it says how much of it is built, and how high. Taller buildings have longer shadows, and shadows change with the season, so this also gives a height to every building that has none on the map. One pixel of the images is 10 m wide, so the model sees where buildings stand and how large they are, but not their exact corners. The images can also lie some metres beside your land. The tool finds out how far, and moves them back.

The model was trained for this tool with images of 160 city areas of 10 × 10 km on six continents. Six other areas, in San Francisco, Washington DC, Phoenix, Valencia, Jeddah and Riyadh, were kept out of the training, so they could be used as a fair test. Another part of Jeddah and of Riyadh was used for the training.

### 4. Draw every building

The maps, the images and the lines of your land each have their own faults. So the tool uses them together:

| What is known | How the building is drawn |
| --- | --- |
| People drew it on the map | The outline keeps its form. Maps are often drawn over a picture that was not quite in place, so a whole neighbourhood can stand a few metres beside its land. It is moved back as one, by the way that about 40 buildings around tell together. Only where many buildings are still beside their land after that, each one is moved into its own lot. |
| A computer drew it, on a small piece of land | Such outlines miss corners and join neighbours. The building gets the sides of its lot, as far from the edge as the outline and the neighbourhood say. |
| No map has it, on a small piece of land | It gets the sides of its lot too. The distances come from the satellite images and from the houses around: in one street, houses stand about as far from the street and from their neighbours. |
| No map has it, on a large site | It is traced from the images, with right angles. Smaller buildings than 200 m² are not drawn this way. |
| No map has it, and it stands across several pieces of land | The long halls of a market can be like this. Where the images show open ground running through the building that one piece of land would get, the halls are traced from the images too. |

The field *Outline comes from* says which of these was used.

Four things in the images can look like a building that no map has, so the tool checks them:

- **A yard.** A house on a narrow lot fills only a part of it. There the half of the lot that looks most like a roof decides.
- **More of the same house.** A terrace or a paved yard can look like a larger roof. Where people drew a house on a lot, the images add no second one.
- **A tower that leans.** The satellite sees tall buildings a little from the side, so a tower covers some of the ground next to it. Nothing new is drawn there.
- **A car park in the low sun of winter.** In the newest images it can look like a roof, in the images of the whole year it does not. A new building does the same, but there the place has changed. So nothing new is drawn where the place still looks as it did six years ago. The tool does not use this rule where many plants grow, because leaves can hide a roof in summer.

**The wall of a site is not a building.** Sometimes people drew a housing compound, a palace or a school with its wall as one large building. The second map then shows the real buildings inside. The tool uses those when the outline is 1,500 m² or larger, they cover 10 to 60% of it, and the images show open ground between them. Some outlines are only a yard, such as a container yard, a parade ground or the garden of a palace. So an outline of 8,000 m² or more is also left out when the images show less than 30% of it as built and nothing high in it. The buildings inside are drawn when the second map has them or the images show them. A garage can have a lawn on its roof, so a green outline stays when the map calls it a car park. An outline with a recorded height or number of floors always stays.

**What is gone is left out.** The maps still show houses in districts that were pulled down years ago. The tool leaves a building out when one of these is true:

- Its place is flat, bare ground in the newest images.
- Its place does not look like the image from six years ago any more, it lost its edges and shadows, and hardly anything built is seen there now. All of the three newest images must show this, because haze or snow on one day can look the same.
- A computer drew it, and the images show nothing at all there.
- It is large, the images of six years ago show a building and the newest ones do not. A building in the deep shadow of a tower stays, because the images cannot tell.

**Mistakes of a computer are left out.** Some outlines that a computer drew are car parks, pits or shadows. The tool leaves such an outline out in each of these cases:

- The newest images, or the images of the whole year, show hardly any roof on 300 m² or more.
- The images of the whole year show nothing built there, whatever its size. Something new may stand there now, such as parked trucks, but it is not the building of the map.
- Part of it lies on a building that people drew. In tests in San Francisco and Washington DC, what is left over beside such a building was no building of its own in about three of four cases.
- It is smaller than 60 m² and stands where people drew nearly all buildings.

Where one outline of a computer covers several pieces of land, each piece gets its own part. A piece on which the images show hardly any roof gets none.

**What grew gets its new height.** The map may still have the height of an older, lower building. The tool uses the new height when a building of 600 m² or more is measured more than 1.6 times as high as the map says, plus 6 m, and nothing within 80 m is as tall.

**A tower must have a shadow.** Maps also hold the planned height of towers that are still low, or were never built. A tower throws a long shadow. So the tool does not use a recorded height of 150 m or more when the images show less than half of it, and there is no shadow of that length behind the building in any of the newest images. The building then gets the height of the images.

**Tall buildings get narrower towards the top.** Height times outline would give a tower too much floor space, above all where it stands on a wide low base. When the map knows the parts of a building, the tool uses their mean height. If not, the building fills its outline up to 25 m, and every floor above has 1,500 m² at most. San Francisco measured the mean height of its buildings [by laser](https://data.sf.gov/d/ynuv-fyni). For 649 of them with a part higher than 30 m, height times outline gives 24% too much floor space, and this rule 4%.

All buildings are in the result, also those without jobs, such as homes. Where the map knows that a building is a car park, a garage, a shed, a storage tank or something similar, it has no jobs either, whatever the land use says.

### 5. Give every building its use

A building takes the use of the land it stands on. A building on several pieces of land is divided between them by area. A part less than 3 m wide only shows that the two maps do not fit exactly, so its area goes to the other land under the building. When that is one piece of land, the layer shows the whole outline. Land that is in the layer twice counts once.

### 6. Count floors and jobs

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

### 7. Make the heat map

The jobs of every building are spread over a radius with the same curve as the *Kernel Density* tool of ArcGIS. The radius is 400 m, about 5 minutes on foot, for layers up to 150 km², and 800 m for larger ones.

### 8. Find the pressure zones

1. For each use, every place gets a rank from 0 to 100 by its job density.
2. The **pressure index** is the average of these ranks. A use with more jobs counts more. An index of 80 is a rank. It does not mean 80% of anything.
3. The highest 10% of the index becomes zones. Very small ones are dropped (6 ha with the radius of 400 m, 25 ha with 800 m).
4. A zone with at least half the jobs of the busiest zone is **primary**. The others are **secondary**.
5. Places that are as dense as these zones but have one or two uses only are added as **specialised**.

### 9. Test the zones

The tool draws the zones again with 5, 15 and 20% instead of 10%, with a smaller and a larger radius, and with equal weights. The report shows how much stays the same.

## When a source does not answer

No source is needed alone, so the tool can go on working for years:

| What fails | What the tool does |
| --- | --- |
| The files of the building map | It reads a second copy of the same map, which is made for drawing. |
| The list of building map editions | It reads the newest edition from the public store of the map. |
| The second building map | It goes on without it. |
| Both building maps | It draws all buildings from the satellite images and the lines of your land. |
| The image archive on Amazon Web Services, or its newest image is older than 30 days | It reads the same images from the archive of Microsoft. |
| Both image archives | It goes on with the building maps and the usual heights. |
| The images from six years ago | It goes on without them. |
| Maps and images | It stops and says so. |

The report says which sources were used.

## Why not the 3D buildings of Esri?

Esri has a world layer of 3D buildings, and ArcGIS Pro can show it. The [terms of Esri](https://www.esri.com/content/dam/arcgisonline/docs/tou_summary.pdf) do not allow a tool to download its content and work with it. So this tool reads open building maps, which also hold the buildings that cities give to Esri Community Maps, and draws and measures the rest itself. If you have a layer of 3D buildings that you may use, you can give it to the tool as your buildings layer.

## Limits

- **Jobs are estimates.** They are not a census. The figures for floor area come from the UK and the USA.
- **Empty buildings look full.** The tool cannot see empty shops or a wrong land use name.
- **Outlines drawn by the tool are not a survey.** They follow the lines of the land, the maps and images with pixels of 10 m. Small yards and bays of a building are missing, and small buildings close together on one large site look like one.
- **Heights from images are not exact.** A typical building is off by 1 to 4 m, and very tall towers come out too low.
- **A change shows late.** It shows when a clear new image exists or when the building map is updated: after days in dry places, after weeks in cloudy ones. In the far north, the newest image used in winter can be from autumn. A small change, such as one more floor, cannot be seen in the images. It shows only when the map is updated.
- **Some buildings are still missing or gone.** On a large site, a small building that no map has cannot be seen, and a long one less than 12 m wide is often missed too. A single house that was pulled down can stay in the result until the map changes. The report shows for how much of the job land a building was found.
- **Zones are not official borders** of a city centre, and they do not measure traffic.
- **The 10% is a choice.** Other limits give other zones, and the report shows them.
- **Jobs outside buildings are missing**, such as street markets, building sites and drivers.

## Sources

| Data | Used for | Licence |
| --- | --- | --- |
| [Overture Maps](https://docs.overturemaps.org/), buildings, newest edition at every run | Outlines, floors, heights | ODbL 1.0 |
| [Google and Microsoft outlines](https://source.coop/vida/google-microsoft-osm-open-buildings), joined by VIDA, of May 2024 | Outlines where the first map has nothing | ODbL 1.0 |
| [Copernicus Sentinel-2](https://registry.opendata.aws/sentinel-2-l2a-cogs/), newest images at every run, and one from six years before | Outlines, heights, new and removed buildings | Free and open, credit needed |
| *Employment Density Guide*, 3rd edition, Homes and Communities Agency, November 2015 | Floor area for one job | Figures cited |
| *Commercial Buildings Energy Consumption Survey* (CBECS) 2018, Table B1, US Energy Information Administration | Floor area for one job | US public data |
| [OpenStreetMap iD tagging schema](https://github.com/openstreetmap/id-tagging-schema) and [Wikidata](https://www.wikidata.org/) | Teaching the word model, and some of the names it knows by heart | ISC, CC0 |
