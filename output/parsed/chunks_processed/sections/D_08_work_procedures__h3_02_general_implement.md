# D. OPERATION

## 8. WORK PROCEDURES

### ▶ GENERAL IMPLEMENT

#### <Safety precautions for rotavator>

Never remove the safety cover of the rotavator.

Do not remove the PTO shaft cover and safety cover on the universal joint.

When adjusting each part, disengage the PTO and stop the engine in advance.

When driving on a road, keep the PTO disengaged.

Also, keep the rotavator lowered on a road as long as it does not hit the ground.

For the universal joint, its inner shaft and outer shaft should be overlapped at least 15cm.

Check that the universal joint is firmly fixed to the tractor and rotavator shaft.

![](images/2f774ff50f64e4281810e4bba2e9a5561c77a58e23fdb636fc0a7f8397352beb.jpg)

<details>
<summary>flowchart</summary>

```mermaid
graph LR
  Start["Start"] --> Step1["(1)"]
  Step1 --> Step2["(2)"]
  Step2 --> Step3["(3)"]
  Step3 --> Step4["(4)"]
  Step4 --> Step5["(5)"]
  Step5 --> Step6["(6)"]
  Step6 --> Step7["(7)"]
  Step7 --> Step8["(8)"]
  Step8 --> Step9["(9)"]
  Step9 --> Step10["(10)"]
  Step10 --> End["Finish"]
  Step9 -.-> Backword["Backword"]
  A["A: Border"] -.-> A
  A -.-> A
```
</details>

#### 1. Sequential returning plowing pattern

- This pattern can be useful in a well-planned field in a good condition.
- The border shown in the figure is the effective plowing width of the rotavator and should be set a little narrower than three times of one plowing width.
• The starting point is the ending point.
- Plow in a sequential pattern from (1) to (6) and in a circular pattern from (7) to (18).
- When driving forward to plow, have the bank on the right side.
- Be careful not to press already plowed soil with the wheels.

![](images/883bd4618c348f503e7d2138feb7d3e49ebb10b6a9a43d3d0dffd7b56dd6d2f0.jpg)

<details>
<summary>flowchart</summary>

```mermaid
graph LR
  A["Turning"] --> B["Moving direction"]
  B --> C["Backward"]
  C --> D["Start"]
  D --> E["Component (1)"]
  E --> F["Component (7)"]
  F --> G["Component (2)"]
  G --> H["Component (6)"]
  H --> I["Component (3)"]
  I --> J["Component (5)"]
  J --> K["Component (4)"]
  K --> L["Component (18)"]
  L --> M["Component (14)"]
  M --> N["Component (10)"]
  O["Finish"] -.-> P["A: Border"]
```
</details>

#### 2. Alternating returning plowing pattern

- This pattern is useful for narrow or short fields or poorly planned fields in which are not easy to turn.
- In the figure, the plowing width for (1), (2), (3) and (4) should be overlapped with the one for (5), (6) and (7) for approx. 10 cm.
- For the sections (1) to (7), perform plowing in an alternating pattern. For the sections (8) to (19), plow in a circular pattern.
• Refer to the sequential returning pattern for other details.

![](images/0625609b2563a25944ca1a0662305f431cd713856b1037291611dc1da462fc2b.jpg)

<details>
<summary>flowchart</summary>

```mermaid
graph LR
  Start["Start"] --> Step1["(1)"]
  Step1 --> Step2["(2)"]
  Step2 --> Step3["(3)"]
  Step3 --> Step4["(4)"]
  Step4 --> Step5["(5)"]
  Step5 --> Step6["(6)"]
  Step6 --> Step7["(7)"]
  Step7 --> Step8["(8)"]
  Step8 --> End["(12)"]
  End --> Finish["Finish"]
  Finish --> Direction["Moving direction"]
  Direction --> Backward["Backward"]
  Backward --> A["A: Border"]
```
</details>

#### 3. Land leveling pattern

- The land leveling work may be performed after crushing soil or not.
- The vehicle speed can be set faster when performing the land leveling work with soil crushed already.
- When working in a wet field, fill the field with a sufficient amount of water so that the trace of plowing cannot be seen.
- The border shown in the figure should be set a little narrower than two times of one plowing width.
• Refer to the alternating returning pattern for other details.
