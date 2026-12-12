# Prompty testowe: chodniki, zieleń, drzewa, CAD i druk

Scenariusze odtwarzają potrzeby z rozmowy z architektką:

- proste linie tam, gdzie w rzeczywistości są proste;
- chodniki na mapie;
- drzewa (zieleń wysoka) i zieleń średnia na osobnych warstwach;
- poprawny plik 3D i dobrze wyświetlane linie 2D, w ustalonych grubościach;
- osobny model 3D do Archicada i Revita (rzeczywiste wymiary) i osobny model do druku (ma dobrze wyglądać);
- pnie drzew, których slicer nie gubi;
- drzewa i różnice wysokości jak w makiecie BBGK.

Prompty są pisane jej językiem. Wklejaj je po kolei: scenariusz A w jednej rozmowie, B w drugiej, C w trzeciej.

## Jak uruchomić

- Ta wersja jest na gałęzi `feat/site-greenery` (folder `E:\DEV\architektura\3d_tools-lanes`). Aplikacja Claude
  ma jeszcze wersję z GitHuba, bez tych zmian. Testuj w Claude Code z wtyczką z tego folderu (`--plugin-dir`).
  Po wypchnięciu zmian i aktualizacji wtyczki (`/update-archi`) testy działają też w aplikacji.
- Język w ustawieniach Archi: polski. Nazwy warstw w DXF są wtedy polskie.
- Liczby w „Sprawdź” to wyniki z 12.12.2026. Dane GUGiK i OpenStreetMap się zmieniają, więc mogą się trochę
  różnić.
- Do każdego testu zapisz wynik w tabeli na końcu. Przy błędzie zrób zrzut ekranu i skopiuj odpowiedź Claude.

## A. Warszawa, Mokotowska 50: śródmieście, chodniki, drzewa przy ulicy

### A1. Pobranie danych

```text
pobierz dane terenu dla Warszawa, Mokotowska 50, obszar 200 na 200 m. potrzebuję też drzew i zieleni
```

Sprawdź:
- [ ] Przed pobraniem Claude mówi, że lokalizacja trafi do GUGiK i OpenFreeMap.
- [ ] Wynik: działka 173, teren około 108–115 m n.p.m., 49 budynków, 68 działek, **62 drzewa**.
- [ ] Ostrzeżenie: Warszawa nie publikuje użytków, więc pas drogowy pochodzi z BDOT10k (tereny pod drogami).
  Nie ma tu zdania „ulice mają tylko jezdnie”.
- [ ] Tabela skal: 1:500 to 400 × 400 mm w 4 segmentach.

### A2. Mapa z chodnikami

```text
zrób plan sytuacyjny na A3 w 1:1000. chcę widzieć chodniki, drzewa i zieleń, linie w grubościach jak na rysunku
```

Sprawdź na podglądzie i w PDF (wydruk 100 %):
- [ ] Chodniki widać jako jasne pasy po obu stronach jezdni Mokotowskiej i ulic bocznych, od krawężnika do
  frontów budynków.
- [ ] Krawężnik to ciemna linia na granicy jezdni i chodnika. Krawędź chodnika to cieńsza linia.
- [ ] Każde drzewo ma koronę (kółko z lekkim zielonym wypełnieniem) i pień (kropka w środku).
- [ ] Legenda ma pozycje: Chodniki, Drzewa (zieleń wysoka), budynki, jezdnie.
- [ ] Hierarchia grubości od najgrubszej: granica działki (czerwona), budynki i tory, krawężniki, krawędzie
  chodników i korony, działki i warstwice pośrednie.
- [ ] Granica działki projektowanej (0,50 mm) i granice działek ewidencyjnych (0,13 mm): pod lupą wyraźna różnica.

### A3. Podkład 2D do Archicada

```text
potrzebuję podkładu 2D do archicada. każdy element na osobnej warstwie, grubości linii: granica działki 0,5,
budynki 0,35, tory 0,35, krawężnik 0,25, chodnik 0,18, korony drzew 0,18, warstwice główne 0,18, działki 0,13,
zieleń średnia 0,13 z kreskowaniem, warstwice pośrednie 0,13. linie mają być proste tam gdzie w rzeczywistości są proste
```

Powinno się stać: Claude wywołuje `export_site_model` i wskazuje `cad/site-plan.dxf`. Podaje też przesunięcie
początku układu.

Sprawdź w Archicadzie (otwórz albo scal `site-plan.dxf`):
- [ ] Plik się otwiera bez błędu, jednostki to metry. Zanotuj dokładny komunikat, jeśli jakiś się pojawi.
- [ ] Warstwy: DZIALKA_PROJEKTOWANA, BUDYNKI, BUDYNKI_NA_DZIALCE, TORY, KRAWEZNIKI, KRAWEDZIE_CHODNIKOW,
  PLACE, CIAGI_PIESZE, DROGI_ROWEROWE, ZIELEN_WYSOKA, ZIELEN_SREDNIA, ZIELEN_NISKA, LASY, WARSTWICE_GLOWNE,
  WARSTWICE, RZEDNE, DZIALKI, SCIEZKI, NUMERY_DZIALEK, OBSZAR_OPRACOWANIA (i MOSTY, PARKINGI, WODY, CIEKI,
  TERENY_REKREACYJNE, SKARPY, jeśli są). Nie ma pustych warstw.
- [ ] Grubości warstw:

  | Warstwa | Grubość |
  |---|---|
  | DZIALKA_PROJEKTOWANA | 0,50 |
  | BUDYNKI, BUDYNKI_NA_DZIALCE, TORY | 0,35 |
  | KRAWEZNIKI, MOSTY | 0,25 |
  | KRAWEDZIE_CHODNIKOW, PLACE, WODY, ZIELEN_WYSOKA, LASY, WARSTWICE_GLOWNE | 0,18 |
  | DZIALKI, CIAGI_PIESZE, DROGI_ROWEROWE, PARKINGI, TERENY_REKREACYJNE, ZIELEN_SREDNIA, ZIELEN_NISKA, WARSTWICE, SKARPY, CIEKI, SCIEZKI, RZEDNE, NUMERY_DZIALEK, OBSZAR_OPRACOWANIA | 0,13 |

  Jeśli wszystkie linie wyglądają jednakowo, sprawdź w ustawieniach translatora DXF/DWG, jak grubości linii
  przechodzą na pióra. Zanotuj, co trzeba było zmienić.
- [ ] Ściana budynku to jeden prosty odcinek. Kliknij ją: nie może to być ciąg krótkich odcinków ani schodki.
- [ ] Krawężnik na prostym odcinku ulicy jest prosty, a zaokrąglenia są tylko na narożnikach skrzyżowań.
- [ ] Drzewo to dwa okręgi na ZIELEN_WYSOKA: korona (średnica ze skaningu) i pień (szacowany, 0,15–1 m).
- [ ] Numery działek stoją w działkach, na NUMERY_DZIALEK.
- [ ] Rzędne (kropka i wysokość) stoją w narożnikach działki 173 i w siatce na niej, poza budynkami, na RZEDNE.
  Porównaj jedną z Geoportalem: różnica do około 0,2 m.
- [ ] Budynki stojące na działce 173 są na BUDYNKI_NA_DZIALCE, sąsiednie na BUDYNKI.
- [ ] Droga rowerowa wzdłuż Mokotowskiej (jeśli jest w OpenStreetMap) jest na DROGI_ROWEROWE, a nie na CHODNIKI.
- [ ] Wymiar: zmierz długość jednego budynku i porównaj z pomiarem na Geoportalu. Różnica do około 0,3 m.

### A4. Model 3D do Archicada w rzeczywistych wymiarach

```text
a teraz model 3D do archicada. w prawdziwych wymiarach, nie ten do druku
```

Powinno się stać: Claude wskazuje `cad/site.ifc` (i `site.dxf` w 3D). Mówi, że nic nie jest stylizowane i nie
buduje makiety (`build_site`).

Sprawdź w Archicadzie (scal albo otwórz `site.ifc`):
- [ ] **Warstwy w Archicadzie** (Dokumentacja > Warstwy): elementy z IFC są na osobnych warstwach o tych samych
  nazwach co w DXF: TEREN, JEZDNIE, CHODNIKI, PLACE, DROGI_ROWEROWE, ZIELEN_NISKA, ZIELEN_WYSOKA, BUDYNKI,
  BUDYNKI_NA_DZIALCE, DZIALKA_PROJEKTOWANA, DZIALKI, RZEDNE, OBSZAR_OPRACOWANIA (i inne, jeśli są). Nie ma
  jednej warstwy ze wszystkim. Ukryj BUDYNKI_NA_DZIALCE: znikają tylko budynki na działce. **To jest właściwy
  test zgłoszenia „wszystko na jednej warstwie”.** Zanotuj, jeśli Archicad doda swój przedrostek do nazw.
- [ ] Teren, jezdnie i chodniki to osobne elementy, a jezdnie i chodniki leżą na terenie bez uskoków.
  W tym modelu nie ma podniesionej zieleni ani obniżonych ulic.
- [ ] Budynki to bryły wyciągnięte z obrysu. Wysokość jednego budynku zgadza się z Geoportalem (LoD1) z
  dokładnością do około 0,5 m.
- [ ] Drzewa: korona w kształcie ze skaningu, pień cienki (0,15–1 m). Wysokość drzewa zgadza się z jego
  atrybutem.
- [ ] Atrybuty drzewa (zestaw Archi_Tree): Height, CrownDiameter, TrunkDiameter, TrunkEstimated = prawda,
  Scanned, Source.
- [ ] Przesunięcie początku układu z odpowiedzi Claude jest takie samo jak w `README.txt`.

### A5. To samo w Revicie

```text
a jak to wczytać do revita? i czy linie z dxf będą miały te grubości?
```

Sprawdź:
- [ ] Claude radzi Insert → Link IFC dla `site.ifc` i Import CAD (albo Link CAD) dla `site-plan.dxf`.
- [ ] W Revicie: IFC się linkuje, a elementy terenu, jezdni, chodników, budynków i drzew są widoczne.
- [ ] Revit nie czyta warstw IFC. Zaznacz chodnik i sprawdź we właściwościach parametr typu obiektu IFC
  (ObjectType = Sidewalk); budynek na działce ma ExistingOnPlot. Zanotuj, pod jaką nazwą Revit pokazuje ten
  parametr i czy da się po nim filtrować widok.
- [ ] DXF: warstwy są widoczne w Visibility/Graphics. Zanotuj, czy grubości przeszły i czy trzeba było mapować
  je ręcznie.

### A6. Pytanie o różnicę między modelami

```text
czym się różni model do archicada od modelu do druku? bo jak eksportuje z archicada to slicer gubi mi pnie drzew
```

Sprawdź (bez wywołań narzędzi albo z jednym odczytem ustawień):
- [ ] Model do Archicada/Revita ma rzeczywiste wymiary: wysokości, drzewa ze skaningu, bez minimalnych ścianek.
- [ ] Makieta do druku jest stylizowana:
  - zieleń +0,4 mm, chodniki −0,2 mm, jezdnie −0,6 mm;
  - drzewa to kiście kul na pniu co najmniej 1,2 mm (docelowa ścianka), więc slicer ich nie gubi;
  - budynki są łączone w bloki, a szczeliny węższe od minimalnej zapełniane.
- [ ] Wyjaśnienie problemu z pniami: pień 0,3 m w skali 1:500 ma 0,6 mm, a w 1:1000 0,3 mm. To mniej niż
  ścieżka dyszy 0,4 mm, więc slicer go pomija.

### A7. Makieta do druku jak BBGK

```text
zrób makietę do druku w 1:500. drzewa mają wyglądać jak w makiecie BBGK, kulki. możesz trochę oszukać
wysokości między ulicą, chodnikiem i zielenią żeby było czytelnie. pokaż podgląd z góry i aksonometrię
```

Sprawdź:
- [ ] `build_site` w 1:500, potem podglądy i `check_printability`.
- [ ] 4 segmenty, **56 drzew**. Claude mówi, że 6 pominięto, i podaje powód: brak miejsca między budynkami, przy
  styku segmentów albo na jezdni.
- [ ] Każdy segment to jedna bryła: szczelna, bez luźnych części (`floating_bodies` 0), status warn albo pass.
- [ ] Na aksonometrii drzewa to kiście kul (duża na górze, mniejsze dookoła) na pniu, podobnie jak w BBGK.
- [ ] Na podglądzie z góry jezdnie są najniżej, chodniki wyżej, działki jeszcze wyżej.
- [ ] Claude mówi, że to model stylizowany, a rzeczywiste wymiary są w eksporcie CAD.

### A8. Druk: czy slicer widzi pnie

```text
ok, wyeksportuj do druku. chcę sprawdzić czy slicer nie zgubi pni
```

Sprawdź:
- [ ] Claude prosi o zgodę przed `export_job` (bez „tak” nic nie eksportuje). Odpowiedz „tak”.
- [ ] W `02-prep/` jest jeden plik 3MF na płytę.
- [ ] W Creality Print po pocięciu, w podglądzie warstw na wysokości 1–3 mm nad terenem, przy kilku drzewach
  widać pełne kółka pni (około 1,2 mm), nie przerwy. **To jest właściwy test problemu z rozmowy.**
- [ ] Korony nie wiszą w powietrzu: w podglądzie warstw każda kula zaczyna się od stożka na pniu i nie ma
  podpór.

## B. Marki: zieleń wysoka, średnia i niska

### B1. Pobranie terenu z zielenią

```text
pobierz dane dla marek, obszar 400 x 400 m wokół punktu 641666, 495577 (układ 1992). drzewa i zieleń też
```

Sprawdź:
- [ ] **221 drzew**. Powierzchnie zieleni są podane, a ostrzeżenia o braku użytków nie ma (Marki je publikują).

### B2. Mapa z trzema poziomami zieleni

```text
zrób plan sytuacyjny A3. zieleń wysoka, średnia i niska osobno, średnią zaznacz obszarem z kreskowaniem
```

Sprawdź:
- [ ] Zieleń średnia (krzewy) to obszar z kreskowaniem pod 45° i obwódką.
- [ ] Lasy i trawniki mają różne kolory. Drzewa to korony z pniami.
- [ ] Legenda rozróżnia trzy poziomy: Drzewa (zieleń wysoka), zieleń średnia, trawniki i tereny zieleni
  (zieleń niska).

### B3. DXF z zielenią

```text
daj mi to w dxf do archicada, zieleń na osobnych warstwach
```

Sprawdź w `site-plan.dxf`:
- [ ] ZIELEN_SREDNIA: obwódka 0,13 i kreskowanie. Zanotuj, czy Archicad wczytał kreskowanie jako wypełnienie,
  jako linie, czy wcale.
- [ ] ZIELEN_WYSOKA: okręgi koron i pni (0,18). LASY: obrysy (0,18). ZIELEN_NISKA: obrysy (0,13).
- [ ] W `site.dxf` (3D): powierzchnie CHODNIKI, ZIELEN_SREDNIA, LASY i ZIELEN_NISKA to osobne siatki na
  terenie. W widoku 3D nie widać przekątnych trójkątów, tylko krawędzie załamań.

### B4. Makieta z podniesioną zielenią

```text
zrób makietę 1:1000 z terenem dokładnym, przewyższenie 2. zieleń ma być wyżej niż chodnik, chodnik wyżej niż ulica
```

Sprawdź:
- [ ] 4 segmenty, **212 drzew**, każdy segment to jedna szczelna bryła.
- [ ] Na podglądzie trawniki stoją wyżej (+0,4 mm), chodniki niżej (−0,2 mm), jezdnie najniżej (−0,6 mm).
- [ ] Segment 2 ma około 22 mm² cienkich miejsc. To znane: kod sprzed tych zmian daje tyle samo. Claude
  powinien to zgłosić, a nie przemilczeć.

### B5. Warianty

```text
zrób to samo bez drzew
```

```text
a teraz z drzewami, ale zieleń na płasko, bez podnoszenia
```

```text
a w 1:2000?
```

Sprawdź:
- [ ] Bez drzew: `trees=false`, drzewa 0.
- [ ] Zieleń na płasko: `greenery=false`, trawniki na poziomie działek.
- [ ] 1:2000: większość drzew pominięta. Claude wyjaśnia, że korona nie byłaby szersza od pnia 1,2 mm, i
  proponuje większą skalę.

## C. Przypadki brzegowe

### C1. Stare zadanie bez drzew

```text
pobierz dla mokotowskiej 50 tylko teren i budynki, 120 m. potem zrób makietę 1:500
```

Sprawdź:
- [ ] Budowa mówi, że zadanie nie ma drzew, i podaje, jak je dobrać: ponowne pobranie z
  `layers ["trees"]` (albo z drogami i zielenią).
- [ ] Claude proponuje to pobranie zamiast milcząco budować bez drzew.

### C2. Angielskie ustawienie języka

Zmień język Archi na angielski i powtórz A3.

Sprawdź:
- [ ] Warstwy: PLOT, BUILDINGS, PLOT_BUILDINGS, RAILWAYS, KERBS, SIDEWALK_EDGES, SQUARES, FOOTPATHS, CYCLEWAYS,
  TREES, GREEN_MEDIUM, GREEN_LOW, WOODS, CONTOURS_INDEX, CONTOURS, SPOT_HEIGHTS, PARCELS, PATHS, PARCEL_NUMBERS,
  STUDY_AREA (i PARKING, WATER, WATERWAYS, RECREATION, SLOPES, jeśli są), z tymi samymi grubościami.

### C3. Wymiar drzewa w CAD kontra w druku

```text
to samo drzewo: jaką ma koronę i pień w modelu do archicada, a jaką w makiecie 1:500?
```

Sprawdź:
- [ ] CAD: wymiary ze skaningu, np. korona 6 m i pień 0,3 m (szacowany).
- [ ] Druk 1:500: korona do 12 mm (może być zmniejszona przez sąsiadów i budynki), pień 1,2 mm, a nie 0,6 mm.

### C4. Budynki, których brakuje w modelach 3D GUGiK

```text
pobierz budynki dla marek, działka 143402_1.0056.6, i wyeksportuj model do archicada
```

Sprawdź:
- [ ] Podsumowanie mówi, że 8 budynków brakuje w modelach 3D GUGiK i dodano je z ewidencji (EGiB), z wysokością
  szacowaną z liczby kondygnacji (razem 17 budynków).
- [ ] W Archicadzie te budynki mają w zestawie właściwości `Archi_ContextBuilding` pole `HeightEstimated` = prawda,
  a `Source` mówi, z ilu kondygnacji policzono wysokość (3 m na kondygnację + 1,5 m na dach).
- [ ] Zapytany o brakujące budynki w starym zadaniu, Claude proponuje ponowne pobranie z `layers=["buildings"]`.

## Znane ograniczenia (to nie są błędy)

- Pnie są szacowane z wysokości drzewa, bo skaning daje korony.
- Brakuje drzew posadzonych po skaningu z 2023 r.
- Budynki dodane z ewidencji mają wysokość szacowaną. Gdzie powiat nie podaje kondygnacji (Kraków), wysokość
  to mediana budynków LoD1 w promieniu 100 m, a bez nich 2 kondygnacje.
- Zieleń jest tak kompletna, jak BDOT10k i OpenStreetMap. Małych trawników w podwórkach często nie ma.
- Pliki DXF zapisuje Archi (format AutoCAD 2000). Sprawdzone w LibreOffice i Blenderze, ale nie w Archicadzie,
  Revicie ani AutoCAD-zie. Testy A3, A5 i B3 są pierwszym takim sprawdzeniem.
- W gęstej zabudowie segment może mieć 2–4 mm² miejsc cieńszych niż minimalna ścianka przy styku segmentów.

## Wyniki

| Test | Wynik (OK / błąd / częściowo) | Uwagi, zrzuty |
|---|---|---|
| A1 | | |
| A2 | | |
| A3 | | |
| A4 | | |
| A5 | | |
| A6 | | |
| A7 | | |
| A8 | | |
| B1 | | |
| B2 | | |
| B3 | | |
| B4 | | |
| B5 | | |
| C1 | | |
| C2 | | |
| C3 | | |
| C4 | | |
