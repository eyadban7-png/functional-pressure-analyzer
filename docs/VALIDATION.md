# How it was tested

All runs were made with version 1.0.1, which calculates in the same way as 1.0.2. They were made in December 2026 with ArcGIS Pro 3.0 and the settings the tool starts with.

## 1. Jobs and zones, against counted jobs

The US Census publishes the number of jobs in every city block (LODES 8, workplace file, 2024). The tool never reads these counts. They were used only afterwards, to see how close it comes.

| | San Francisco | Washington DC |
| --- | ---: | ---: |
| Pieces of land | 154,475 | 132,202 |
| Pieces of land with jobs | 28,877 | 7,704 |
| Counted jobs | 729,550 | 672,632 |
| Estimated jobs | about 1,660,000 | about 1,550,000 |
| Estimated ÷ counted | 2.27 | 2.34 |
| Zones, share of the city | 9.5% | 10.7% |
| **Zones, share of the counted jobs** | **67.3%** | **73.8%** |
| Best possible share with the same area | 75.3% | 80.4% |
| Counted jobs of the main centre inside the zones | 88% | 91% |

What this shows:

- **The zones are useful.** With about a tenth of the city they hold more than two thirds of the counted jobs. That is close to the best that zones of this size can do.
- **The totals are not a count.** The figures of the guide describe full buildings, and the tool gives about twice the counted jobs. If you know the real total, enter it.

San Francisco was used while the method was built. Washington was run afterwards with the same method.

### Where the tool was wrong

- **A missed hospital.** UCSF Parnassus in San Francisco has 36,584 counted jobs in the block where they are registered, and no zone covers it.
- **A false zone.** Hunters Point Shipyard in San Francisco has about 11,000 estimated jobs and none in the counts. It is a closed naval yard where buildings still stand.
- **Land use names that are wrong or missing.** The city's own layer calls the block of San Francisco City Hall open space, so it got no jobs. Another 8,455 pieces of land there have no name.

The counts have limits too. Some employers register all their staff at one address, and people who work for themselves are not in them.

## 2. Heights

### Against laser measurements

The US Geological Survey measures cities from the air with lasers. This is the most exact source there is. Two of these surveys were compared with the heights the tool measured in the satellite images, and with the heights written on the building map. The building model never saw these cities while it learned.

| | San Francisco, survey of 2023 | Phoenix, survey of 2020 |
| --- | ---: | ---: |
| Buildings compared (100 m² and more) | 7,837 | 9,360 |
| **Heights from the images:** half are closer than | **3.0 m** | **0.7 m** |
| Heights from the images, total against the laser | 0.90 | 0.86 |
| Heights on the map: half are closer than | 1.3 m | 0.7 m |
| Heights on the map, total against the laser | 0.95 | 0.90 |

The total counts every height with the area of the building. So the images give about 10% less than the laser, most of it in tall towers.

### Buildings that grew

The map still had old, low heights for 31 larger buildings in the centre of San Francisco. The tool noticed them and used the new height. For 27 of the 31, the new height is closer to the laser. The typical error of these buildings fell from 31 m to 13 m. In Phoenix it noticed 20, and 11 of the 17 that the laser covers became better. Some of the others may have been built after 2020.

### Against heights on the building map

| City | Heights from the images | WSF 3D | Microsoft |
| --- | ---: | ---: | ---: |
| San Francisco | 1.8 m | 2.3 m | 5.4 m |
| Washington DC | 1.3 m | 2.0 m | 4.2 m |
| Phoenix | 0.9 m | 1.6 m | 1.9 m |
| Valencia | 4.4 m | 5.3 m | 7.8 m |

Half of the buildings are closer to the height on the map than this. [WSF 3D](https://geoservice.dlr.de/web/maps/eoc:wsf3d) of DLR and the building height data of Microsoft are world data sets made from satellite images too. Both are fixed at one date, while the tool reads the newest images at every run. Few buildings in Jeddah and Riyadh have a height on the map, so there is no such test for them.

## 3. Buildings that came or went

Cities change, and the tool should notice. To test this, the same places were run with the images of December 2021, December 2023 and December 2026. The tool, the model and the rules were the same each time.

![The same district of Jeddah in December 2021 and December 2026: above the satellite images, below the buildings and heights the tool sees in them](images/change_jeddah.jpg)

In a part of Jeddah of 6 × 7 km:

- **New buildings.** The tool draws 182 buildings that the map does not have. In the images of December 2021, 26 of them were not there yet, together 9.6 hectares. Two thirds of that area is in the new district above. In the images of December 2023, 10 were not there yet.
- **Demolished buildings.** 258 hectares of buildings on the map stand on ground that is flat and bare today, because whole districts were cleared. The images of December 2021 still show buildings on 65% of that area, and those of December 2023 on 1%. The tool leaves these buildings out.

Two thirds of this place, with the district in the picture, lie in an area that was also used to train the building model. The model learned there from the map, which lacks the new buildings and still shows the demolished ones. So the training did not give it these answers.

In a part of Riyadh of 5 × 4 km the tool draws 169 buildings that the map does not have. In the images of December 2021, 40 of them were not there yet, together 7.8 hectares. No building there was left out. This place was not used for the training.

In the two American cities, everything the tool drew or left out was checked by eye on aerial photos of 2023 to 2025 and on the satellite images:

- **Left out:** 3 buildings in San Francisco and 5 in Washington. All 8 are really gone.
- **Drawn:** 49 buildings in San Francisco and 47 in Washington. About half are real buildings that the map does not have. The others are paved yards, car parks and similar places, and a few are not clear. Together they hold 0.3% of the jobs, so they hardly change the result.

### In winter, far north

A low sun makes long shadows, and they can hide buildings. The centres of six northern cities were run as on days in winter, and compared with a run on a summer day. The table counts buildings of 300 m² and more that the building model did not see in the newest images.

| City | Sun above the horizon | Not seen in winter | Not seen in summer | Standing buildings left out |
| --- | ---: | ---: | ---: | ---: |
| Reykjavik | 8 to 14 degrees | 112 of 346 | 5 | **10** |
| Helsinki | 10 to 20 degrees | 9 of 1,024 | 4 | 0 |
| Copenhagen | 11 to 14 degrees | 11 of 1,032 | 2 | 0 |
| Edinburgh | 11 to 14 degrees | 20 of 994 | 4 | 0 |
| Berlin | 13 degrees | 11 of 1,134 | 11 | 0 |
| London | 14 to 15 degrees | 26 of 1,268 | 7 | 0 |

After this test two rules were added. The tool no longer uses images with the sun below 10 degrees. With the sun below 20 degrees, it leaves out a building only when the other seasons do not show it either. In Reykjavik, with the images of today, no standing building is left out any more. The newest image it uses there in December is from early November.

### Limits

The tool sees a new or taller building only when a clear image shows it, and a new image comes about every 5 days. One extra floor is too small to see in pixels of 10 m. Not every drawn shape is a building, so check a new one before you count on it. The field *Outline comes from* says which buildings were drawn from the image.

## 4. Land use names

Four lists of names were made for these tests. The tool had not seen them before.

| Names | Languages | Right at the first try | Right now |
| --- | ---: | ---: | ---: |
| 705 names, the way planning offices write them | 34 | 681 (96.6%) | 704 |
| 650 classes from laws and city plans | 38 | 507 (78.0%) | 650 |
| 1,198 detailed uses, such as *Food and beverage* or *Car repair* | 32 | 1,091 (91.1%) | 1,198 |
| 849 classes of national standards | 28 | 750 (88.3%) | 849 |

After each test the reader was corrected, and it now knows most of these names by heart. So only the first try is a fair test: 3,029 of 3,402 names, or 89%.

### In real layers

Real layers are less tidy: codes, short forms, spelling mistakes, and fields that hold something else. So the tool also read public land use layers from ArcGIS Online, only their tables, in about 35 languages. Names were drawn at random and checked by hand. The first 700 names were used to correct the reader. The table shows the names drawn after that, which the tool had not seen before.

| Names drawn at random | Languages | Read right | Not known, no jobs there | Not known, jobs missed | Read wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| 500 names from about 177 layers | 30 | 418 | 38 | 13 | 31 |
| 414 names from 69 other layers | 18 | 337 | 27 | 14 | 36 |

A name of a meadow or a yard that is not known changes nothing, because it has no jobs. So 820 of 914 names, or 90%, led to the right result. They were then used to correct the reader too.

The second list showed the weakest point: names of city centres, such as *Centro urbano* or *Stadtmitte*, and names of old towns. The tool now knows them in about 70 languages.

**Berlin, in two languages.** The land use map of Berlin has the names of its classes and of its types of land in German and in English, 146 names in all. The tool had not seen them. At the first try 127 of them, or 87%, led to the right result. The mistakes were names that hold the word of another use: *5-storey* was read as a store, and *mixed vegetation* as mixed use. So the rules now look for the word that decides, and a list of 602 such names is part of the tests.

**General words and detailed activities.** Known names were put beside general words such as *zone*, *land for* or *用地*, in more than 40 languages. The reader missed 17% of these 36,671 made-up names. It now passes over such words and reads nearly all of these names right. This shows the repair, not a fair test, because the tool now holds the same words. A dictionary of 50,000 English and 50,000 Arabic words then showed rules that took a part of a word for the whole: *Hospitality* was read as a hospital. The rules now look at whole words. About 1,900 names of detailed activities in Arabic and English were added too.

Names from other sources are harder. Of 11,428 names of places the first model had never seen, it answered 77%, and 78% of its answers were right. The rest are listed for you as not known.

**In a new city, expect about nine of ten names to be read right.** Look at the list under Options before you trust a result: names the tool does not know come first.

## 5. How much the settings matter

Share of the zone area that stays the same when one setting changes. 1.00 means no change.

| One setting changed | San Francisco | Washington DC |
| --- | ---: | ---: |
| Busiest 5% instead of 10% | 0.51 | 0.50 |
| Busiest 15% | 0.67 | 0.68 |
| Busiest 20% | 0.50 | 0.50 |
| Radius of 200 m instead of 400 m | 0.73 | 0.67 |
| Radius of 600 m | 0.79 | 0.79 |
| Same weight for every use | 0.71 | 0.67 |

The limit of 10% matters most, so say which one you used when you show the zones. The report has this table for your own data.

## 6. A city the tool had never seen: Berlin

The land use map of Berlin gives the real use of every block. The tool read 4,283 blocks of three central districts, 103 km², and chose the right field by itself. After 12 minutes it had about 1,140,000 jobs in 22,724 buildings, and 16 zones.

Berlin is known for its two centres, and the tool found both. The primary zone, with 38% of the jobs, holds Friedrichstraße, Alexanderplatz and Potsdamer Platz. The largest secondary zone, with 12%, lies at Zoo station and Kurfürstendamm. No count of jobs for these blocks was at hand, so only the places were compared, not the numbers.

## 7. When a source fails

Each source was switched off on purpose, in the centre of San Francisco:

| What was missing | What the tool did |
| --- | --- |
| The list of building map editions, and the first image archive | It read the map from its store and the images from the second archive. The images are the same there, pixel by pixel. |
| The whole building map | It drew all buildings from the images: 1,091 blocks with 762,000 jobs, against 895,000 jobs with the map |
| All images | It went on with the building map and usual heights |
| Map and images | It stopped with a clear message, and no folder was left behind |

## 8. The parts, one by one

| Check | Result |
| --- | --- |
| Buildings read by the tool and Overture's original file, for one city centre | 14,104 buildings, none missing, total area 0.46% smaller |
| Heat map and *Kernel Density* of ArcGIS | Same surface, highest value 5,933.21 and 5,933.23 |
| Floors worked out from recorded heights and recorded floors, about 6,000 buildings with jobs in 19 city centres | Within 3% on average for offices, education, hotels and hospitals, 4% to 12% too many for industry, public buildings, warehouses and shops |
| Floor area against San Francisco's own records | 1.14 times |

## 9. Unusual inputs

These runs ended well or stopped with a clear message:

| Input | What happened |
| --- | --- |
| The same land in four forms: degrees (WGS 84), Web Mercator, a shapefile with Arabic names, and a GeoPackage saved to a folder with an Arabic name | The same number of jobs in all four |
| Land use kept as numbers, with the names in a domain or in subtypes, also in a layer from the web | It read the names |
| Pieces of land with curved edges, heights, measures, holes or several parts | The same area as in ArcGIS, within 0.2% |
| Every piece of land twice in the layer | It said how many pieces are copies and left them out. The result is the same as with the land once |
| One tenth of the pieces without a shape, and another tenth without a name | It went on with the rest and said how many it left out |
| Land made up in Sydney, Singapore, Tokyo, Suva, Quito and Reykjavik, with names in English, Japanese, Spanish and Icelandic | A result in every city |
| A layer without a coordinate system, an empty layer, a layer without names, or one with homes and parks only | A clear message in the form, before the run |
| Land in the open sea | A clear message at the end: no buildings were found |

## 10. Not tested

- ArcGIS Pro versions newer than 3.0. The calculation was also tested outside ArcGIS Pro with newer Python libraries (Python 3.12, NumPy 2.5, SciPy 1.18).
- Basic and Standard licences. Esri lists every tool it uses as part of the Basic licence.
- Cities outside the USA against counted jobs.

## Run the checks yourself

With the source package and the Python that comes with ArcGIS Pro:

```
python -m pytest tests
python tests/check_toolbox.py C:\Temp
python tests/validate_lodes.py <results folder> <table of counted jobs per block>
```

The first command takes a minute and needs no internet. The second runs the tool on a part of the sample data, so copy the folder `Sample data` beside `tests` first.
