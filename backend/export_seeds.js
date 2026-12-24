const fs = require('fs');
const path = require('path');
const { generateGuidewireData } = require('../server/src/guidewireSeed');
const { generateTwiaBillingData } = require('../server/src/twiaSeed');

const gwData = generateGuidewireData();
fs.writeFileSync(path.join(__dirname, 'guidewire_seed.json'), JSON.stringify(gwData, null, 2));
console.log('Exported guidewire_seed.json successfully');

const twiaData = generateTwiaBillingData();
fs.writeFileSync(path.join(__dirname, 'twia_seed.json'), JSON.stringify(twiaData, null, 2));
console.log('Exported twia_seed.json successfully');
