//Simple Multi-Linear Regression Implementation with Brain.js.
const dataTable = [
  { size: 1000, bedrooms: 3, location: 'Urban', price: 200 },
  { size: 1500, bedrooms: 4, location: 'Suburban', price: 250 },
  { size: 2000, bedrooms: 4, location: 'Rural', price: 180 },
  { size: 1200, bedrooms: 3, location: 'Urban', price: 220 },
  { size: 1700, bedrooms: 4, location: 'Suburban', price: 270 },
  { size: 1400, bedrooms: 3, location: 'Rural', price: 190 },
  { size: 1600, bedrooms: 3, location: 'Urban', price: 230 },
  { size: 1800, bedrooms: 4, location: 'Suburban', price: 260 },
  { size: 1100, bedrooms: 2, location: 'Rural', price: 150 },
  { size: 1300, bedrooms: 2, location: 'Urban', price: 210 },
  { size: 1250, bedrooms: 3, location: 'Suburban', price: 240 },
  { size: 1550, bedrooms: 4, location: 'Urban', price: 280 },
  { size: 1350, bedrooms: 3, location: 'Rural', price: 170 },
  { size: 1450, bedrooms: 3, location: 'Suburban', price: 260 },
  { size: 1650, bedrooms: 4, location: 'Rural', price: 200 },
  { size: 1750, bedrooms: 4, location: 'Urban', price: 270 },
  { size: 1850, bedrooms: 4, location: 'Suburban', price: 300 },
  { size: 1950, bedrooms: 4, location: 'Rural', price: 210 },
  { size: 1150, bedrooms: 2, location: 'Urban', price: 220 },
  { size: 1050, bedrooms: 2, location: 'Suburban', price: 230 },
  { size: 2000, bedrooms: 3, location: 'Urban', price: 290 },
  { size: 1400, bedrooms: 3, location: 'Suburban', price: 250 },
  { size: 1700, bedrooms: 4, location: 'Rural', price: 180 },
  { size: 1500, bedrooms: 3, location: 'Urban', price: 240 },
  { size: 1800, bedrooms: 4, location: 'Suburban', price: 270 },
  { size: 2000, bedrooms: 4, location: 'Rural', price: 190 },
  { size: 1200, bedrooms: 3, location: 'Urban', price: 220 },
  { size: 1700, bedrooms: 4, location: 'Suburban', price: 270 },
  { size: 1400, bedrooms: 3, location: 'Rural', price: 190 },
  { size: 1600, bedrooms: 3, location: 'Urban', price: 230 }
];

// Given data, conver into a value between 0 and 1.
function normalize(value, min, max) {
    return (value - min) / (max - min)
}

function denormalize(value, min, max) {
    return value * (max - min) + min
}

// Hot encoding
function encodeLocation(location) {
    switch(location) {
        // Array indicates [Urban, Suburban, Rural], only one can be 1 at a time
        case 'Urban': return [1, 0, 0]
        case 'Suburban': return [0, 1, 0]
        case 'Rural': return [0, 0, 1];
        default: return [0, 0, 0];
    }
}
// Define min and max for normalization
const sizeMin = 1000;
const sizeMax = 2000;
const bedroomsMin = 2;
const bedroomsMax = 4;
const priceMin = 150;
const priceMax = 270;

const net = new brain.NeuralNetwork({
    hiddenLayers: [4, 4] // two hidden layers with 4 nodes each
});

// Generate training data
// Array of input features from dataTable
//                            .map goes through each item in dataTable and returns a new array.
const trainingData = dataTable.map(data => ({
    input: [normalize(data.size, sizeMin, sizeMax),
            normalize(data.bedrooms, bedroomsMin, bedroomsMax),
            // Hot encoding for location
            // Spread operator (...) to flatten the array
            ...encodeLocation(data.location),
    ],
    output: [normalize(data.price, priceMin, priceMax)]
}))

// Train the network
net.train(trainingData, {
    iterations: 1000, // Epochs
    log : true, // Log progress to console
    logPeriod: 100 // Log every 100 iterations
})

// Make a prediction
const newHouse = {
    size: 1350,
    bedrooms: 3,
    location: 'Urban'
};

const normalizedInput = [
    normalize(newHouse.size, sizeMin, sizeMax),
    normalize(newHouse.bedrooms, bedroomsMin, bedroomsMax),
    ...encodeLocation(newHouse.location)
];

const normalizedOutput = net.run(normalizedInput)
// Denormalize the output price, to get real-world value
const realOutput = denormalize(normalizedOutput[0], priceMin, priceMax)

document.getElementById('output').innerText = 'Prediction for house: $' + realOutput.toFixed(2) + 'k';