# Qwen3-ASR unabhängiges Review – Übergabe

Stand: 2026-12-19  
Zweck: vollständige, unabhängige Prüfung des Components durch eine nachfolgende AI

Dieses Dokument ist ein privater Arbeitsauftrag und keine Veröffentlichung von
Benchmark- oder Qualitätsversprechen. Die Rohdaten, Referenzquellen und lokalen
Modelle bleiben privat.

## Auftrag und Qualitätsziel

Prüfe das gesamte Repository unabhängig auf mathematische Korrektheit,
Modelltreue, numerische Stabilität, Speicher- und Thread-Sicherheit,
Fehlerbehandlung, Portabilität, API-Verträge, Paketierung und belegbare
Qualität. Das Ziel ist die bestmögliche korrekte und zuverlässige
Implementierung für klar definierte Hardware- und Nutzungsszenarien.

„Mathematisch absolut die beste Implementierung“ ist ohne festgelegte
Zielfunktion, Hardware, Datenverteilung und Nebenbedingungen keine beweisbare
Aussage. Nicht mit einem solchen Anspruch starten. Stattdessen:

1. Korrektheit gegen die originale Modellspezifikation und verifizierte
   Checkpointdaten belegen.
2. Qualitäts-, Laufzeit- und Ressourcen-Ziele messbar definieren.
3. Änderungen nur auf reproduzierbarer Evidenz aufbauen und gegen diese Ziele
   validieren.
4. Keine Überlegenheit behaupten, die nicht durch passende Vergleichsdaten
   abgesichert ist.

Die offizielle Python-Implementierung und `qwen3-asr.cpp` sind nützliche
Vergleichspunkte, aber **keine Wahrheitsquelle**. Ein gemeinsamer Fehler,
ein Fehler in einer Referenz oder eine Abweichung zur originalen
Modellspezifikation darf nicht ungeprüft übernommen werden. Maßgeblich sind
nachvollziehbare Primärquellen, Modellkonfiguration und -gewichte, mathematische
Herleitungen und unabhängige Tests.

## Vorgehen für die übernehmende AI

### 1. Zustand sichern und Repository vollständig erfassen

- Vor Änderungen Branch, HEAD, Status, ungetrackte Dateien, Submodule und
  lokale Änderungen prüfen. Nichts überschreiben oder bereinigen, was nicht
  eindeutig zur eigenen Änderung gehört.
- `README.md`, `CHANGELOG.md`, Lizenz-/Drittanbieterhinweise, CMake- und
  Buildskripte, alle öffentlichen Header, sämtliche Produktionsquellen,
  Converter, Downloader/CLI, Tests, Fixtures und vorhandene Review-Dokumente
  lesen.
- Einen vollständigen Komponenten- und Datenflussplan erstellen: Checkpoint
  → Conversion → GGUF → Laden → Audiofeatures → Encoder → Decoder/
  Aligner → öffentliche API/CLI → Packaging.
- Veraltete Dokumentation als Behauptung behandeln, die gegen den aktuellen
  Code und aktuelle Testevidenz zu verifizieren ist. Insbesondere können
  `docs/QWEN3_ASR_DESIGN.md` und ältere Handoffs Aussagen zum Converter und
  Backend enthalten, die nicht mehr zum heutigen Stand passen.

### 2. Originalmodell und Mathematik unabhängig verifizieren

Für jeden Schritt die Quelle, Gleichung, Dimensionen, Datenlayouts,
Randbedingungen und erwarteten Invarianten dokumentieren. Nicht nur
Funktionsnamen oder Ergebnisse aus einem Referenzprojekt vergleichen.

- **Audio-Frontend:** Samplingrate, Mono-/Normalisierungsvertrag,
  Fensterfunktion, FFT, Hop-Length, Padding, Mel-Filterbank und deren
  Skalierung, Feature-Längen sowie Behandlung kurzer und langer Audios gegen
  die originale Qwen-Spezifikation und reproduzierbare Testvektoren prüfen.
- **Checkpoint-Konvertierung:** Safetensors-Indizes und alle Shards abdecken;
  Quell-Tensoren, Formen, Transpositionen, GGUF-Namen, Tensor-Typen und
  Metadaten einzeln nachweisen. Jedes relevante Tensor muss genau einmal
  korrekt zugeordnet sein. Fehlende, doppelte und unbekannte Tensoren müssen
  sichtbar fehlschlagen statt stillschweigend ignoriert zu werden.
- **Gewichtswerte:** Für F32/F16 Konvertierungen Referenzwerte numerisch
  vergleichen. Für Q8_0/Q4_1 Dequantisierung und Quantisierungsfehler mit
  unabhängigen kleinen Testmatrizen prüfen; Toleranzen begründen, nicht
  erraten. GGUF-Ladeerfolg allein beweist keine korrekte Konvertierung.
- **Encoder/Decoder:** Layer-Normen, Residualpfade, Aktivierungen,
  Attention-Skalierung und -Masken, GQA, RoPE/M-RoPE, Positions- und
  Feature-Mapping, KV-Cache, Logit-Berechnung und Token-Reihenfolge gegen
  originale Konfiguration und Primärquellen herleiten. Shapes und
  Zwischenergebnisse mit kleinen deterministischen Testfällen prüfen.
- **Prompting/Decoding:** Sprach- und Task-Tokens, Zeitstempel-/Spezialtokens,
  Stopbedingungen, Dekodierstrategie und leere/fehlerhafte Ausgaben prüfen.
  Sprachangabe und tatsächliches Schriftsystem der Ausgabe separat
  kontrollieren.
- **ForcedAligner:** Als separates Modell und separates Produktverhalten
  prüfen. Klassen-zu-Zeit-Abbildung, Zeitauflösung, Transcript-Tokenisierung,
  Grenzwerte, Monotonie und Out-of-audio-Verhalten mathematisch herleiten.
  Nur mit vertrauenswürdigen Transkripten und Referenzzeitstempeln
  qualifizieren; ASR-WER ist keine Aligner-Metrik.
- **Numerik und Laufzeit:** Überläufe, NaN/Inf, Rundung, Akkumulationspräzision,
  Softmax-/Norm-Stabilität, Pufferlängen, Integer-Casts, Cache-Lebensdauer,
  Parallelität, Abbruch, Fehlerpropagierung und Ressourcenfreigabe untersuchen.
- **Backends:** CPU, CUDA und Vulkan getrennt verifizieren. Tatsächlich
  verwendetes Backend, Fallbacks, Speichertransfers, Geräteauswahl und
  Präzision müssen aus Laufzeitdaten belegbar sein; eine Backend-Option oder
  erfolgreiche Kompilierung beweist keine GPU-Ausführung.

### 3. Unabhängige Validierung und kontrollierte Optimierung

- Primärquellen und Revisionen festhalten: originale Qwen-Dokumentation/
  Modellkonfiguration, Checkpoint-Revision/Hashes, GGUF-Spezifikation,
  GGML-Revision und die im Benchmark tatsächlich verwendeten Referenz-Commits.
- Für kritische mathematische Operationen unabhängige Testvektoren oder
  hochpräzise kleine Referenzrechnungen erstellen. Wo sinnvoll, Property-
  und Differentialtests verwenden; Differentialtests gegen eine Referenz
  allein sind nicht ausreichend.
- Testen: Tensor-Mapping und -Werte, Parser-/GGUF-Grenzen, lange und kurze
  Audios, Sprach-/Token-Ränder, Fehlerfälle, Wiederverwendung einer Instanz,
  parallele Instanzen, CPU/GPU-Fallback und reale Inferenz.
- Vor Performance-Arbeit einen reproduzierbaren Baseline-Lauf sichern.
  Änderungen einzeln messen; Korrektheit und Qualität dürfen nicht durch
  schnellere, aber fehlerhafte Ausgaben ersetzt werden.
- WER/CER-Normalisierung, Sprache, Ausfälle, Anzahl der Clips, Varianz und
  Konfidenz der Stichprobe offenlegen. Quantisierungen separat gegen F16
  bewerten; kleine Differenzen in einer 16-Clips-pro-Sprache-Stichprobe
  nicht als statistisch gesicherte Verbesserung ausgeben.
- Für ForcedAligner unabhängige Timestamp-Fehler, Coverage, fehlende/extra
  Wörter, Monotonie und Grenzen messen. Recognition und Alignment nicht
  vermischen.

### 4. Bericht und Änderungen

Der Review-Bericht soll enthalten:

- vollständige geprüfte Bereiche und ausdrücklich nicht geprüfte Bereiche;
- Findings mit Schweregrad, Datei und Zeile, konkretem Fehlerpfad,
  mathematischer/empirischer Begründung, Auswirkung und reproduzierbarem
  Testfall;
- bestätigte Eigenschaften getrennt von Hypothesen und offenen Fragen;
- priorisierte Korrekturen und messbare Abnahmekriterien;
- Build-/Test-/Benchmark-Kommandos, Umgebungsdaten, Ergebnisse und Grenzen;
- keine „best/elite/state of the art“-Aussage ohne passende Evidenz.

Keine spekulativen Umbauten. Erst Findings belegen, dann kleine, gezielte
Änderungen vornehmen und die dazugehörigen Tests ausführen. Fehler nicht
verschlucken und keine Erfolgsausgaben für fehlgeschlagene Läufe erzeugen.
Keine Commits, Pushes, Releases, öffentlichen Uploads, destruktiven
Bereinigungen oder externen Übertragungen privater Quellen/Modelle/Daten ohne
ausdrückliche Freigabe des Projektbesitzers.

## Bereits vorliegende Vergleichsevidenz

### Umgebung und Methodik

- Rechner: Windows 11, AMD Ryzen 7 9800X3D, NVIDIA GeForce RTX 3060 mit
  12 GB VRAM.
- Die hier aufgeführten Läufe nutzten vier Threads. CUDA-Build: sm_86.
- FLEURS-Test: gepinnte Revision, 112 verifizierte Clips, 7 Sprachen,
  je 16 Clips. WER für Arabisch, Deutsch, Spanisch, Hindi und Französisch;
  CER für Chinesisch und Japanisch.
- Latenzen sind Warm-Run-Inferenzzeiten pro Clip; RTF ist gesamte
  Inferenzzeit dividiert durch gesamte Audiodauer. Modellladezeit ist nicht
  enthalten.
- C++-Referenzzeiten sind localhost-HTTP-Roundtrips einschließlich Upload
  und Server-I/O und deshalb nicht direkt mit nativen In-Process-Zeiten
  vergleichbar.
- Die Rohdaten und Run-Metadaten liegen privat unter
  `.data/2026-12-19_comparison/`. Pro Zusammenfassung sind Modell-/Audio-/
  Manifest-Hashes, Backend, Laufzeitdaten und Einzelclips gespeichert.

### Unser Component: vollständige CUDA-FLEURS-Matrix

| GGUF-Modell | WER | CER | p50 pro Clip | RTF |
|---|---:|---:|---:|---:|
| 0,6B F16 | 11,96 % | 8,96 % | 372 ms | 0,037 |
| 0,6B F32 | 11,91 % | 8,89 % | 497 ms | 0,049 |
| 0,6B Q8_0 | 11,91 % | 9,03 % | 313 ms | 0,031 |
| 0,6B Q4_1 | 17,29 % | 13,44 % | 302 ms | 0,030 |
| 1,7B F16 | 7,57 % | 7,65 % | 682 ms | 0,068 |
| 1,7B F32 | 7,62 % | 7,65 % | 5.875 ms | 0,597 |
| 1,7B Q8_0 | 7,47 % | 7,65 % | 483 ms | 0,048 |
| 1,7B Q4_1 | 11,18 % | 9,86 % | 410 ms | 0,040 |

Die Werte sind eine kleine Smoke-Stichprobe und kein allgemeingültiger
Qualitätsnachweis. F32 zeigt hier keinen erkennbaren Qualitätsgewinn; 1,7B
F32 ist auffällig langsam. Q8_0 ist in dieser Stichprobe ein interessanter
Qualität-/Geschwindigkeits-Kompromiss. Q4_1 ist schneller, verliert aber
messbar Qualität. Diese Beobachtungen sind zu reproduzieren, bevor daraus
Produktdefaults abgeleitet werden.

### Referenzvergleiche und wichtige Warnung

- Die offizielle Transformers-Referenz lief für 0,6B und 1,7B mit FP16 auf
  CUDA auf denselben 112 FLEURS-Clips.
- `qwen3-asr.cpp` lief mit 0,6B F16 und Q8_0 auf CPU auf denselben Clips.
  Die dokumentierte Unterstützung deckt hier nicht die vollständige
  GGUF-Matrix ab.
- Bei der offiziellen Referenz hatten **5/16 chinesische 0,6B-Clips** und
  **6/16 chinesische 1,7B-Clips** weniger als 25 % CJK-Buchstaben in der
  Ausgabe; es gab überwiegend andere Schriftsysteme. Ihre gemessenen
  FLEURS-CER-Werte von 58,44 % bzw. 59,82 % sind daher als
  Integrations-/Sprach-Ausgabe-Anomalie zu untersuchen, nicht als sauberer
  Qualitätsbeweis gegen diese Referenz oder für unser Component.
- Auf CPU lag die 0,6B-F16-Qualität von Component und C++-Referenz nahezu
  gleichauf. Die C++-Transkripte stimmten auf den meisten Sprachen exakt
  überein; seine HTTP-Zeiten enthalten zusätzliche Transport-/Serverkosten.
- Diese Messungen beweisen keine allgemeine Überlegenheit. Die offizielle
  Sprach-Ausgabe-Anomalie muss zunächst auf Datenzuordnung, Prompt,
  Sprachparameter, Decoding und Referenzverhalten geprüft werden.

## Umfang der vorhandenen Benchmarkläufe

Vollständig mit je 112 FLEURS-Clips:

- Component CUDA: alle 8 ASR-GGUF-Varianten.
- Component CPU: 0,6B F16/F32/Q8_0/Q4_1 sowie 1,7B F16.
- Offizielle Transformers CUDA-FP16-Referenz: 0,6B und 1,7B.
- `qwen3-asr.cpp` CPU-Referenz: 0,6B F16 und Q8_0.

Die CPU-FLEURS-Matrix ist **nicht** für alle acht GGUF-Varianten vollständig.
Die vier separaten ForcedAligner-GGUFs sind nicht Teil dieser ASR-WER/CER-
Matrix; dafür fehlen passende Ground-Truth-Zeitstempel. Entsprechende Gates
und bestehende Ziele stehen in
`docs/QWEN3_ASR_QUALITY_BENCHMARK_CHARTER.md`.

Die gemessenen Ergebnisse wurden mit 17 bestehenden Python-Tests ergänzt;
alle 17 liefen erfolgreich. Das ersetzt keine vollständige Code-,
Converter-, Backend- oder wissenschaftliche Modellprüfung.

## Zu prüfende Dokumente und Hinweise

- `docs/QWEN3_ASR_QUALITY_BENCHMARK_CHARTER.md`: Qualitäts-, Vergleichs-,
  Datenschutz- und Veröffentlichungsgrundsätze.
- `docs/QWEN3_ASR_DESIGN.md`: Architektur- und Evidenznotizen; gegen den
  aktuellen Code abgleichen, da Teile älter sein können.
- `README.md`, `CHANGELOG.md`, `THIRD_PARTY_NOTICES.md`: öffentliche
  Versprechen, Build-/Installationsanleitung und Lizenzzuordnung prüfen.
- `.tools-py/qwen3_asr_benchmark/README.md`: lokale Benchmark-Reproduktion.
- Die Benchmark-Skripte unter `.tools-py/qwen3_asr_benchmark/` und die
  Rohdaten unter `.data/2026-12-19_comparison/` sind private Materialien;
  nicht in öffentliche Dokumentation kopieren.

Die offizielle Referenzrevision dieses Benchmarklaufs ist im Run-Metadatum
gespeichert und im privaten Runner festgelegt. Bei einem neuen Quellstand
Revision bewusst neu pinnen, dokumentieren und Ergebnisse nicht unmarkiert
über Revisionsgrenzen hinweg zusammenfassen.
