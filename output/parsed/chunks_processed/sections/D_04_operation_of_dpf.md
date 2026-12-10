# D. OPERATION

## 4. OPERATION OF DPF

### ▶ OPERATION SEQUENCE

![](images/d2efdc7238f0d0c0629367537533c436e6fd718133486d1b29e0b79d51de8023.jpg)

<details>
<summary>flowchart</summary>

```mermaid
graph TD
  A["DPF WARNIG LAMP ON"] --> B["INCREASE ENGINE RPM TO MAX"]
  B --> C["PRESS DPF GENERATION SWITCH FOR 3 SEC."]
  C --> D["ELECTRONIC EXHAUST VALVE OPERATION"]
  D --> E["DPF WARNING LAMP GOES OFF"]
```
</details>

### ▶ LAMPS RELATED TO DPF PROCESS BUZZING

1) Cleaning logic (30% valve operation) is performed at every key-on after electronic exhaust valve learning.

| PROCESS | LAMP STATUS | BUZZING STATUS |
| --- | --- | --- |
| DPF REGENERATION PROCESS REQUIRED | ![](images/c98d9d72ddb8a742969a7297e8922f8d41efb80727eb01e1928fe037a15420c8.jpg)ON | BUZZING 3 TIMES[1 sec. - 1 sec. - 1 sec]BUZZING AGAIN IN 1 MIN. |
| DPF REGENERATION PROCESS START |  | BUZZING 1 TIME[2 sec.] |
| DURING DPF REGENERATION PROCESS | ![](images/ff8df0a8b39df840ed70384ce323baf52974d4a7464eb280602c3ac887e82a33.jpg) ![](images/0648ded40d08d719fd3ccb475c3fd4207f78abac272e1c184d2c9c6c47514c8c.jpg)ON ON |  |
| DPF REGENERATION COMPLETE | ALL LAMPS GO OFF | BUZZING 3 TIMES[1 sec. - 1 sec. - 1 sec] |

### ▶ ABNORMAL OPERATION DURING DPF REGENERATION PROCESS

- During DPF regeneration, if coolant temperature exceeds 105°C, two indicator lamps turn ON simultaneously (lamp status: [ON] + [ON]).
- During DPF regeneration in Release Mode, if regeneration fails, the warning lamp blinks (lamp status: [BLINK]).
- During DPF regeneration in Release Mode (normal release mode), the warning lamp blinks (lamp status: [BLINK]).
- During DPF regeneration in Release Mode under Force Release, both indicator lamps blink simultaneously (lamp status: [BLINK] + [BLINK]).

### ▶ ENGINE AND DPF MALFUNCTION

- An Engine Sensor Fault for RPM turns the engine/DPF warning lamp ON while the RPM display is OFF (lamp status: [ON], + RPM OFF).
- An Engine Sensor Fault for Coolant Temperature turns the engine/DPF warning lamp ON while the Coolant Temperature display is OFF (lamp status: [ON], + COOLANT TEMP OFF).
- An Electronic Exhaust Valve Fault causes both DPF/engine warning lamps to blink simultaneously (lamp status: [BLINK] + [BLINK]).
- A DPF Fail caused by DPF Damage turns both DPF/engine warning lamps ON simultaneously (lamp status: [ON] + [ON]).
- A DPF Fail caused by DPF Removal turns both DPF/engine warning lamps ON simultaneously (lamp status: [ON] + [ON]).
