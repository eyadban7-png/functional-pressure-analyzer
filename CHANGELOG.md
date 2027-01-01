# Changes

## 2.0.1 · 1 January 2027

- The tool keeps its speed when other windows cover ArcGIS Pro. Until now Windows could move it to the slow cores of the processor. San Francisco took 26 minutes that way, and now takes 14.
- A layer in the memory of ArcGIS with shapes that have no area can no longer close ArcGIS Pro while the tool reads it.

## 2.0.0 · 1 January 2027

This version draws the whole city.

**Buildings**

- All buildings are in the result, also those without jobs, such as homes. Buildings without jobs are grey.
- Neighbourhoods that your layer leaves out are drawn too, in the middle of the city and at its edge.
- A second building map fills the places where the first one has nothing. In part of Cairo the tool now draws 74,400 buildings. Without this map it would be 29,200.
- Outlines that a computer drew, and buildings that no map has, now get the sides of their lot. Before, some of them looked like loose boxes.
- Large buildings that no map has are traced from the satellite images with right angles.
- Long halls that stand across several lots, as in a market, are drawn as they stand and not as one box per lot.
- Car parks and cemeteries that look like a roof in the low sun of winter are left out. The tool also looks at the images of the whole year and of six years ago.
- Where the map of a neighbourhood lies some metres beside its land, the whole neighbourhood is moved back.
- Houses in a row and houses on narrow lots are drawn one by one.
- A large walled site that people drew as one building is now drawn as the separate buildings inside it.
- Very large yards that the map shows as one building, such as a container yard, are left out.
- A tower that is still being built does not count with its planned height any more. The tool looks for its shadow in the newest images.
- Districts that were pulled down are left out. The tool compares the newest images with images from six years ago.
- A new building model. It learned from 160 city areas, and its labels were cleaned of buildings that are gone.
- The floors of a tower on a wide base are not counted over the whole base any more.

**New**

- You can add your own layer of buildings with heights. The tool then uses your outlines, and measures only the heights that are missing.
- A 3D map of the city, with every building at its height. A bookmark takes you to each zone.
- The map has two looks. From far away it shows the heat map and the zones on a trace of all buildings, from close by the buildings in the colours of their use. The borders of the zones are always on top.
- The report lists large buildings on land that your layer calls empty.
- The tool uses the graphics card of the computer. Nothing has to be installed for that.
- Reading the satellite images is much less work for the computer, because open connections are used again.

**Fixed**

- Buildings and land in different coordinate systems now fit together, also when they need different transformations.
- Land with a damaged outline is read correctly or passed over. Before, it could stop the run or close ArcGIS Pro.
- Satellite images that cannot be opened are passed over. Before, one of them could stop the reading.
- A run over a whole city could now and then close ArcGIS Pro, because the memory in which ArcGIS keeps layers broke. The tool now keeps its working layers in a temporary file.

## 1.0.2 · 26 December 2026 · first public version

- The tool has a licence.
- The calculation is the same as in 1.0.1.

## 1.0.1 · 25 December 2026 · not published

- A click on a building now shows the building. Before, a building inside a zone could not be clicked, because the zones lay on top. This was found when the tool was used by hand in the ArcGIS Pro window.
- The sample data comes with a coloured layer, `San Francisco land use.lyrx`.
- The buildings are drawn when the map is closer than 1:15,000. Before, they came at 1:30,000 and hid the zones.
- A recorded height that is too low for the recorded floors is not used any more. The height then comes from the floors. One example is a hotel with 36 floors that was shown as 14 m high.

## 1.0.0 · 25 December 2026 · not published

First complete version.

- One input: a land use layer. The tool finds the field with the names by itself.
- Reads land use names in any language and leaves out uses without jobs.
- Draws the buildings from the newest open building map and measures heights in the newest satellite images with its own building model. It adds new buildings, uses the new height of buildings that grew, and leaves out buildings that are gone.
- Goes on working when a source does not answer: each one has a second source behind it.
- Estimates the jobs in every building, makes a heat map, and draws primary, secondary and specialised pressure zones.
- Two result layers, buildings and pressure zones, with a short report.
- Checked against counted jobs in San Francisco and Washington DC, against laser surveys in San Francisco and Phoenix, and against older images in Jeddah and Riyadh.
- Tried in Berlin, a city it had not seen, with German names. The known centres came out as the main zones.
