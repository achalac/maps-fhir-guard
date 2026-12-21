FHIR R4 MedicationRequest, main elements:
- status (required code): active | on-hold | cancelled | completed | entered-in-error | stopped | draft | unknown
- intent (required code): proposal | plan | order | original-order | reflex-order | filler-order | instance-order | option
- medicationCodeableConcept (required): {"coding": [{"system": uri, "code": string, "display": string}], "text": string}
- subject (required): {"reference": "Patient/<id>"}
- encounter: {"reference": "Encounter/<id>"}
- authoredOn: dateTime. If it has a time it must have a time zone, format YYYY-MM-DDThh:mm:ss+zz:zz
- dosageInstruction: [{"doseAndRate": [{"doseQuantity": {"value": decimal, "unit": string, "system": "http://unitsofmeasure.org", "code": UCUM code}}]}]
