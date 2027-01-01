# How it was tested

The runs were made in December 2026 and on 1 January 2027 with version 2.0.0, ArcGIS Pro 3.0 and the settings the tool starts with. Version 2.0.1 gives the same results. It is faster behind other windows and safer with damaged outlines, see the [changes](../CHANGELOG.md). Where a figure comes from version 1, the text says so.

## 1. Outlines of the buildings

### Against the outlines of the cities

San Francisco and Washington publish exact outlines of their own buildings. The tool never reads them. They were used only afterwards, to see how close it comes. Both cities were tested three times.

- **As the tool runs.** People drew most buildings of these cities on the open map, so this shows a city with a good map.
- **Without the hand-drawn outlines.** They were hidden from the tool. It had only outlines by a computer, the lines of the land and the satellite images, as in cities where few people have drawn buildings.
- **Without any map in a quarter of the city.** All outlines were hidden in squares of 200 m, spread over the city. There the tool had only the satellite images, the lines of the land, and the houses in the squares around.

| Buildings of 40 m² and more | San Francisco | Washington DC |
| --- | ---: | ---: |
| Official buildings in the test area | 11,771 | 9,367 |
| **As it runs:** drawn at the right place (half or more in common) | 90% | 89% |
| Area in common, on average | 70% | 80% |
| **Without hand-drawn outlines:** drawn at the right place | 78% | 85% |
| Area in common, on average | 56% | 62% |
| The computer's outlines as they are, area in common | 29% | 15% |
| **Where all outlines were hidden:** part of the built area that was drawn | 78% | 74% |
| Buildings drawn there that stand on a real building | 96% | 96% |
| Area in common, on average | 50% | 50% |

The whole of Washington was compared as well, all 138,747 official buildings of this size. 93% of them are drawn with half or more in common, and 94% of the drawn buildings stand on an official one.

Drawn at the right place is the F1 score: it counts buildings that are missing and buildings that are drawn too much. Area in common is the part of both outlines together that they share.

In San Francisco the city's outlines stand about 1 m beside the city's own pieces of land. The tool puts the buildings on their land, so it stands 1 m beside these outlines too. After one common move of the whole city by 1 m, the area in common is 81%.

### Two maps that must meet

In Jeddah, part of the north-west was drawn by people, and a computer drew the same houses for another map. Both maps show the same houses, so after the tool has worked on each of them alone, the results should meet. For 1,806 houses:

| | The two maps as they are | After the tool |
| --- | ---: | ---: |
| Typical distance between the two outlines of a house | 2.9 m | **1.1 m** |
| Area in common, on average | 65% | **78%** |
| Houses with more than three quarters in common | 28% | **74%** |

### What the second map adds

Whole neighbourhoods are missing on the first map in some cities. The images still show where buildings stand there, but houses that touch each other come out as one block. With the second map they are drawn one by one. In a test area in Cairo the tool draws 74,400 buildings instead of 29,200, in Amman 39,600 instead of 34,000, and in Riyadh 3,100 instead of 2,200.

### Walled sites

People often drew a walled site as one large building. With the second map the tool draws the buildings inside it instead. In 21 test areas this changed 97 sites, 64 of them in the north of Riyadh. Twenty of them were looked at from above, before and after. Most came out much better, above all palaces, schools and housing compounds of 3,000 m² and more. On smaller sites the second map was sometimes some metres out of place, so the tool leaves all sites under 1,500 m² as they are.

Some very large outlines are only a yard. In 29 test areas, three districts of Berlin, and the whole of Jeddah, San Francisco and Washington there were 16 outlines of 8,000 m² or more, without a recorded height, that the images show as less than 30% built. All were looked at from above. Thirteen were no buildings: container yards, a parade ground, the garden of a palace, a car park, empty land and a railway line on a bridge. Some had a building inside. Two were buildings under construction. The images show these two as high, so they stay. The last one is a garage in Washington with a lawn on its roof, and it stays too.

### Car parks that look like a roof

In the low sun of winter, a car park, a cemetery or empty land can look like a roof in the newest images. So the tool also looks at the images of the whole year and of six years ago. In the whole of Jeddah this left out about 400 shapes of 225,800. In one district all 18 of them were looked at from above: 16 were car parks, a cemetery or empty land, and two are probably buildings. Of 15 more, chosen at random in the rest of the city, 14 had no building and one was a real house. In the test area of San Francisco it left out one shape, a car park, and in Washington none.

### Close-up looks at 31 cities

No city outside the USA was at hand with exact outlines. So the drawn buildings were laid over sharp aerial images and looked at one by one, in eight places of each city: Abha, Abu Dhabi, Alexandria, Amman, Baghdad, Beirut, Cairo, Casablanca, Dammam, Doha, Dubai, Istanbul, Jakarta, Jeddah, Khartoum, Kuwait, Lagos, London, Mecca, Medina, Mumbai, Muscat, Nairobi, New York, Paris, Riyadh, San Francisco, São Paulo, Tokyo, Tunis and Washington.

Most outlines follow the houses well. These are the mistakes that are left:

- **One shape for several houses.** This happens where the land is not divided into pieces, and no map has the houses or a computer drew only parts of them. Examples are the edge of Abha, blocks of villas in the north of Riyadh, and one place in Jakarta.
- **Bright, flat ground that looks like a roof.** A football pitch in London, a school yard in Tunis and a white square in Istanbul were drawn as buildings.
- **Round basins.** At a sewage plant in Washington about 12 open water tanks were drawn as buildings.
- **Deep shadows.** Between the towers of New York some small shapes stand where the street is.
- **Old mistakes of a map.** On a hillside in Mecca and in a shadow in Medina, a few outlines by a computer are still there although nothing stands there.

The aerial images were only used to look at the result. The tool does not read them.

## 2. Jobs and zones, against counted jobs

The US Census publishes the number of jobs in every city block (LODES 8, workplace file, 2024). The tool never reads these counts either.

| | San Francisco | Washington DC |
| --- | ---: | ---: |
| Pieces of land | 154,475 | 132,202 |
| Buildings drawn | 161,625 | 163,667 |
| Buildings with jobs | 34,046 | 11,603 |
| Counted jobs | 729,550 | 672,632 |
| Estimated jobs | about 1,466,000 | about 1,382,000 |
| Estimated ÷ counted | 2.01 | 2.08 |
| Zones, share of the city | 9.6% | 10.7% |
| **Zones, share of the counted jobs** | **66.5%** | **73.8%** |
| Best possible share with the same area | 75.4% | 80.4% |
| Counted jobs of the main centre inside the zones | 87% | 91% |

What this shows:

- **The zones are useful.** With about a tenth of the city they hold about two thirds of the counted jobs in San Francisco and almost three quarters in Washington. That is close to the best that zones of this size can do.
- **The totals are not a count.** The figures of the guide describe full buildings, and the tool gives about twice the counted jobs. If you know the real total, enter it.
- **Version 2 comes closer.** Version 1 gave 2.27 and 2.34 times the counted jobs, mostly because it gave tall towers too much floor space.

San Francisco was used while the method was built. Washington was run afterwards with the same method.

### Where the tool is wrong

- **A missed hospital.** UCSF Parnassus in San Francisco has 36,584 counted jobs in the block where they are registered, and no zone covers it.
- **A false zone.** Hunters Point Shipyard in San Francisco has about 15,100 estimated jobs and none in the counts. It is a closed naval yard where buildings still stand.
- **Land use names that are wrong or missing.** The city's own layer calls the block of San Francisco City Hall open space, so it got no jobs. The report now lists such places under *Worth checking in your layer*. Another 8,455 pieces of land there have no name.

The counts have limits too. Some employers register all their staff at one address, and people who work for themselves are not in them.

## 3. Heights

### Against laser measurements

The US Geological Survey measures cities from the air with lasers. This is the most exact source there is. Two of these surveys were compared with the heights the tool measured in the satellite images, and with the heights written on the building map. The building model never saw these cities while it learned.

| | San Francisco, survey of 2023 | Phoenix, survey of 2020 |
| --- | ---: | ---: |
| Buildings compared (100 m² and more) | 7,998 | 8,746 |
| **Heights from the images:** half are closer than | **2.8 m** | **0.7 m** |
| Heights from the images, total against the laser | 93% | 92% |
| Heights on the map: half are closer than | 1.3 m | 0.7 m |
| Heights on the map, total against the laser | 106% | 104% |

The total counts every height with the area of the building. The tool takes the height from the map where there is one, and from the images for all other buildings and for those that grew.

The images are good for usual buildings and too low for towers. Buildings of 30 to 60 m came out about 8 m too low, and higher ones 12 to 20 m. Buildings under 8 m in San Francisco came out 3.6 m too high, because they stand between higher ones.

By the images, 15 of these buildings in San Francisco had grown since the map was made. The new height was closer to the laser for 11 of them: the typical error fell from 12.0 m to 2.3 m. In Phoenix only one such building could be checked. The laser of 2020 agreed with the map there, so the tool was wrong or the building grew later.

### Floor space of tall buildings

A tower is narrower than its base. San Francisco measured the mean height of its buildings by laser, so the floor space can be checked. For 649 buildings with a part higher than 30 m, height times outline gives 24% too much. With the rule of the tool it is 4%.

### Towers that are not there yet

Building maps also hold the planned height of towers that are still low. The tool looks for the long shadow that such a tower must have. This test was tried on 500 buildings in 20 cities with a recorded height of 150 m or more. One had no shadow: a building site in Jakarta with 270 m on the map. To see whether a real tower can fail, 406 of them in nine cities were looked at again in images from all seasons. None failed.

Below 150 m the shadow is no longer a safe sign: a few real towers failed the test in some months. So the tool does not use it there.

### Against heights on the building map

| City | Heights from the images | WSF 3D | Microsoft |
| --- | ---: | ---: | ---: |
| San Francisco | 1.5 m | 2.3 m | 5.4 m |
| Washington DC | 1.3 m | 2.0 m | 4.2 m |
| Phoenix | 0.7 m | 1.6 m | 1.9 m |
| Valencia | 3.8 m | 5.3 m | 7.8 m |

Half of the buildings are closer to the height on the map than this. [WSF 3D](https://geoservice.dlr.de/web/maps/eoc:wsf3d) of DLR and the building height data of Microsoft are world data sets made from satellite images too. Both are fixed at one date, while the tool reads the newest images at every run. Few buildings in Jeddah and Riyadh have a height on the map, so there is no such test for them.

## 4. Buildings that came or went

Cities change, and the tool should notice. To test this, the tool looked at the same places with the images of December 2021, December 2023 and December 2026. The model and the rules were the same each time.

![The same district of Jeddah in December 2021 and December 2026: above the satellite images, below the buildings and heights the tool sees in them](images/change_jeddah.jpg)

| | South of Jeddah | North of Riyadh |
| --- | ---: | ---: |
| Buildings the tool draws today | 7,837 | 9,912 |
| Mapped buildings it leaves out, because they are gone | 23,719 | 1,451 |
| Part of their area that the images of December 2021 still show | 78% | 44% |
| Part of their area that the images of December 2023 still show | 3% | 25% |
| Buildings it draws that are on no map | 424 | 380 |
| Of these, not there yet in December 2021 | 166 | 230 |
| Of these, not there yet in December 2023 | 70 | 172 |

In the south of Jeddah whole districts were cleared after December 2021. The building maps still show them, and the tool leaves them out. In the north of Riyadh it is the other way round: most of what the maps lack was built in the last five years.

Most of the other buildings that are on no map stood there in 2021 already. The maps had missed them. Some of the buildings the tool leaves out do not show in the images of 2021 either. They were gone before that, or a computer had drawn them where nothing stands.

In Washington the tool drew 78 new row houses on one building site, the old McMillan water works. They are on neither building map, and the city's own outlines do not have them yet. The satellite image of 18 December 2026 shows their roofs. Three smaller groups elsewhere in the city were checked the same way: the sharp aerial images still show bare ground there, and the image of 18 December shows new roofs.

### In winter, far north

A low sun makes long shadows, and they can hide buildings. With version 1, the centres of six northern cities were run as on days in winter, and compared with a run on a summer day. The table counts buildings of 300 m² and more that the building model did not see in the newest images.

| City | Sun above the horizon | Not seen in winter | Not seen in summer | Standing buildings left out |
| --- | ---: | ---: | ---: | ---: |
| Reykjavik | 8 to 14 degrees | 112 of 346 | 5 | **10** |
| Helsinki | 10 to 20 degrees | 9 of 1,024 | 4 | 0 |
| Copenhagen | 11 to 14 degrees | 11 of 1,032 | 2 | 0 |
| Edinburgh | 11 to 14 degrees | 20 of 994 | 4 | 0 |
| Berlin | 13 degrees | 11 of 1,134 | 11 | 0 |
| London | 14 to 15 degrees | 26 of 1,268 | 7 | 0 |

After this test two rules were added. The tool no longer uses images with the sun below 10 degrees. With the sun below 20 degrees, it leaves out a building only when the other seasons do not show it either. After that, no standing building was left out in Reykjavik any more.

### Limits

The tool sees a new or taller building only when a clear image shows it, and a new image comes about every 5 days. One extra floor is too small to see in pixels of 10 m. Not every drawn shape is a building, so check a new one before you count on it. The field *Outline comes from* says which buildings were drawn from the image.

## 5. Land use names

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

## 6. How much the settings matter

Share of the zone area that stays the same when one setting changes. 1.00 means no change.

| One setting changed | San Francisco | Washington DC |
| --- | ---: | ---: |
| Busiest 5% instead of 10% | 0.51 | 0.50 |
| Busiest 15% | 0.67 | 0.68 |
| Busiest 20% | 0.51 | 0.50 |
| Radius of 200 m instead of 400 m | 0.73 | 0.67 |
| Radius of 600 m | 0.80 | 0.80 |
| Same weight for every use | 0.71 | 0.68 |

The limit of 10% matters most, so say which one you used when you show the zones. The report has this table for your own data.

## 7. A city the tool had never seen: Berlin

The land use map of Berlin gives the real use of every block. The tool read 4,283 blocks of three central districts, 103 km², and chose the right field by itself. It drew 66,173 buildings and found about 1,060,000 jobs in 18,144 of them, and 14 zones.

Berlin is known for its two centres, and the tool found both. The primary zone, with 38% of the jobs, holds Friedrichstraße, Alexanderplatz and Potsdamer Platz. The largest secondary zone, with 11%, lies at Zoo station and Kurfürstendamm. No count of jobs for these blocks was at hand, so only the places were compared, not the numbers.

## 8. When a source fails

Each source was switched off on purpose, in the centre of San Francisco:

| What was missing | What the tool did |
| --- | --- |
| Nothing | 2,292 buildings, 1,467 of them with jobs, about 502,000 jobs |
| The second building map | It went on without it: 2,289 buildings, about 502,000 jobs |
| The list of map editions, and the first image archive | It read the map from its store and the images from the second archive, where they are the same pixel by pixel: 2,291 buildings, about 502,000 jobs |
| All satellite images | It used the building maps alone: 2,284 buildings, about 495,000 jobs |
| The first building map | It drew the city from the second map, the lines of the land and the images: 1,764 buildings, about 576,000 jobs |
| Both building maps | It drew the city from the images alone: 1,597 buildings, about 566,000 jobs |
| Both maps and all images, or the whole internet | It stopped within 11 seconds with a clear message, and left nothing behind |

Without the first map, houses that touch each other come out as one shape. So there are fewer buildings, and the jobs come out 13% to 15% higher. The messages of a run say which sources were missing.

## 9. The parts, one by one

| Check | Result |
| --- | --- |
| Buildings read by the tool and Overture's original file, for one city centre | 14,104 buildings, none missing, total area 0.46% smaller |
| Heat map and *Kernel Density* of ArcGIS | Same surface, highest value 5,933.21 and 5,933.23 |
| Floors worked out from recorded heights and recorded floors, about 6,000 buildings with jobs in 19 city centres | Within 3% on average for offices, education, hotels and hospitals, 4% to 12% too many for industry, public buildings, warehouses and shops |
| Floor area against San Francisco's own records | 1.14 times |

## 10. Unusual inputs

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

## 11. Not tested

- ArcGIS Pro versions newer than 3.0. The calculation was also tested outside ArcGIS Pro with newer Python libraries (Python 3.12, NumPy 2.5, SciPy 1.18).
- Basic and Standard licences. Esri lists every tool it uses as part of the Basic licence.
- Cities outside the USA against counted jobs or official outlines.

## Run the checks yourself

With the source package and the Python that comes with ArcGIS Pro:

```
python -m pytest tests
python tests/check_toolbox.py C:\Temp
python tests/validate_lodes.py <results folder> <table of counted jobs per block>
```

The first command takes a few minutes and needs no internet. The second runs the tool on a part of the sample data, so copy the folder `Sample data` beside `tests` first.
