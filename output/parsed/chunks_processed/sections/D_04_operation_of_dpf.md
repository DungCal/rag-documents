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

<table><tr><td colspan="2">ISSUE</td><td colspan="2">LAMP</td><td>LAMP STATUS</td></tr><tr><td colspan="2">COOLANT TEMPERATURE OVER 105°C DURING DPF REGENERATION PROCESS</td><td colspan="2"><img src="images/bf8791406732eea5395e7b78b75d657f988bd076511681e0b82d90d9d05c7f19.jpg"/> <img src="images/107759dfdb2389fc59739e7e7f749663d42eef6047615eeca8e0ade01731409e.jpg"/></td><td>[ON] + [ON]</td></tr><tr><td rowspan="3">RELEASE MODE</td><td>REGENERATION FAILED</td><td colspan="2"><img src="images/152a9db8a76e21ca8b856356016f85fc9b6a1db8dd073ea2390890b3efa00b79.jpg"/> <img src="images/9f5df210cc80dffe3eb754b2cc7bd1fb41a85b63aebcc168cef81e752c787cfc.jpg"/></td><td>[BLINK]</td></tr><tr><td>RELEASE MODE</td><td colspan="2"><img src="images/494f03f4e58a21a895de1cd6345f54819e9a5670816a164ae66ba13e7c85ca64.jpg"/> <img src="images/290f764f097583a14191520ee3affa5111cefcf0196f64c8e8425cf3131ec894.jpg"/></td><td>[BLINK]</td></tr><tr><td>FORCE RELEASE</td><td colspan="2"><img src="images/fdfd3b5c29f307d8ef27a990d72a00e8f87b7f342ad38979d17f26f865deac08.jpg"/> <img src="images/f5e45472b14c3a61cbe7659a9f6c7e0e00ff9cde671ebc22889f22735092174b.jpg"/></td><td>[BLINK] + [BLINK]</td></tr></table>

### ▶ ENGINE AND DPF MALFUNCTION

<table><tr><td colspan="2">ISSUE</td><td>LAMP</td><td>LAMP STATUS</td></tr><tr><td rowspan="2">ENGINE SENSOR FAULT</td><td>RPM</td><td><img src="images/5202d4ff3bdc99a28fe531660167fd31c605288e7241c282a212f448efc8c360.jpg"/> + RPM OFF</td><td>[ON]</td></tr><tr><td>COOLANT TEMPERATURE</td><td><img src="images/ddb4c9f56bd9c278c7d4d973aae5fecd064926c93561dfeb584cb9d0dd5f2ec1.jpg"/> + COOLANT TEMP OFF</td><td>[ON]</td></tr><tr><td colspan="2">ELECTRONIC EXHAUST VALVE FAULT</td><td><img src="images/08de0d715ba2f4292a05892c9b013c9f751d4aa17bed87dc44b908077c058eb2.jpg"/> <img src="images/a54611c8cc48e066f2528a65e7bb91c094edb5184272c8bafbaccfd597a20ef5.jpg"/></td><td>[BLINK] + [BLINK]</td></tr><tr><td rowspan="2">DPF FAIL</td><td>DPF DAMAGE</td><td><img src="images/a039e3b2b09131bcc37fd29f8c40a0682a68cd2e857668d230cd42bb6e20301f.jpg"/> <img src="images/6f9e18724b7523e765be1a9a5bc6ba144625910b3ccc3d53b44169317e2d1e2a.jpg"/></td><td>[ON] + [ON]</td></tr><tr><td>DPF REMOVAL</td><td><img src="images/c4f698f83d720ab7ad6acf6277b6b1556788059cb23dcf39709e55af4747b345.jpg"/> <img src="images/e3b84e369f110d84f7ff7846d7fe771cbc726a54e573db24d800132ea9a5755a.jpg"/></td><td>[ON] + [ON]</td></tr></table>
