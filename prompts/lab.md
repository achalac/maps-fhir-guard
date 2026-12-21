FHIR R4 Observation, main elements:
- status (required code): registered | preliminary | final | amended | corrected | cancelled | entered-in-error | unknown
- code (required): {"coding": [{"system": uri, "code": string, "display": string}], "text": string}
- subject: {"reference": "Patient/<id>"}
- encounter: {"reference": "Encounter/<id>"}
- effectiveDateTime: dateTime. If it has a time it must have a time zone, format YYYY-MM-DDThh:mm:ss+zz:zz
- valueQuantity: {"value": decimal, "unit": string, "system": "http://unitsofmeasure.org", "code": UCUM code}
