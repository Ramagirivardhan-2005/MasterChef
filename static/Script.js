class MasterChefApp {
    constructor() {
        this.currentRecipe = null;
        this.currentRecipeDetails = null;
        this.currentServings = 2; // Default serving size
        this.originalIngredients = []; // Store original ingredients for scaling
        this.initEventListeners();
    }

    initEventListeners() {
        // File upload
        const uploadArea = document.getElementById('upload-area');
        const fileInput = document.getElementById('file-input');
        
        uploadArea.addEventListener('click', () => fileInput.click());
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.style.borderColor = '#2980b9';
            uploadArea.style.background = '#e8f4fd';
        });
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.style.borderColor = '#3498db';
            uploadArea.style.background = '#f8f9fa';
        });
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                this.handleFileSelect(files[0]);
            }
        });

        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                this.handleFileSelect(e.target.files[0]);
            }
        });

        // Buttons
        document.getElementById('predict-btn').addEventListener('click', () => this.predictVegetable());
        document.getElementById('nutrients-btn').addEventListener('click', () => this.getNutrients());
        document.getElementById('recipes-btn').addEventListener('click', () => this.getRecipes());
        document.getElementById('update-serving').addEventListener('click', () => this.updateServingSize());

        // Tab buttons
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', (e) => this.switchTab(e.target.dataset.tab));
        });

        // Serving size change
        document.getElementById('serving-size').addEventListener('change', (e) => {
            this.currentServings = parseInt(e.target.value);
            this.updateServingSize();
        });
    }

    handleFileSelect(file) {
        if (!file.type.match('image.*')) {
            alert('Please select an image file');
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            const preview = document.getElementById('preview-image');
            const placeholder = document.querySelector('.upload-placeholder');
            const predictBtn = document.getElementById('predict-btn');
            
            preview.src = e.target.result;
            preview.style.display = 'block';
            placeholder.style.display = 'none';
            predictBtn.style.display = 'block';
            
            // Store file for upload
            this.selectedFile = file;
        };
        reader.readAsDataURL(file);
    }

    async predictVegetable() {
        if (!this.selectedFile) {
            alert('Please select an image first');
            return;
        }

        this.showLoading();
        
        const formData = new FormData();
        formData.append('file', this.selectedFile);

        try {
            const response = await fetch('/upload', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.showResults(data);
            } else {
                alert('Error: ' + data.error);
            }
        } catch (error) {
            alert('Error uploading file: ' + error.message);
        } finally {
            this.hideLoading();
        }
    }

    showResults(data) {
        document.getElementById('result-image').src = data.image_url;
        document.getElementById('vegetable-name').textContent = data.vegetable;
        document.getElementById('confidence-score').textContent = `Confidence: ${data.confidence}`;
        
        document.getElementById('upload-section').style.display = 'none';
        document.getElementById('results-section').style.display = 'block';
    }

    async getNutrients() {
        this.showLoading();
        
        try {
            const response = await fetch('/nutrients');
            const data = await response.json();
            
            if (data.success) {
                this.displayNutrients(data.nutrients);
            } else {
                alert('Error: ' + data.error);
            }
        } catch (error) {
            alert('Error fetching nutrients: ' + error.message);
        } finally {
            this.hideLoading();
        }
    }

    displayNutrients(nutrients) {
        const container = document.getElementById('nutrients-content');
        container.innerHTML = '';
        
        Object.entries(nutrients).forEach(([key, value]) => {
            const nutrientItem = document.createElement('div');
            nutrientItem.className = 'nutrient-item';
            nutrientItem.innerHTML = `
                <div class="nutrient-name">${this.formatNutrientName(key)}</div>
                <div class="nutrient-value">${value}</div>
            `;
            container.appendChild(nutrientItem);
        });
        
        document.getElementById('nutrients-section').style.display = 'block';
    }

    formatNutrientName(name) {
        return name.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
    }

    async getRecipes() {
        this.showLoading();
        
        try {
            const response = await fetch('/recipes');
            const data = await response.json();
            
            if (data.success) {
                this.displayRecipes(data.recipes, data.regional_focus);
            } else {
                alert('Error: ' + data.error);
            }
        } catch (error) {
            alert('Error fetching recipes: ' + error.message);
        } finally {
            this.hideLoading();
        }
    }

    displayRecipes(recipes, regionalFocus) {
        const container = document.getElementById('recipes-content');
        const regionalInfo = document.getElementById('regional-info');
        
        // Show regional focus with better handling
        if (regionalFocus && regionalFocus !== 'Unknown' && regionalFocus !== 'undefined') {
            regionalInfo.innerHTML = `
                <p>🎯 Showing recipes tailored for <strong>${regionalFocus}</strong> region</p>
            `;
        } else {
            regionalInfo.innerHTML = `
                <p>🌍 Showing general recipes from various cuisines</p>
            `;
        }
        
        container.innerHTML = '';
        
        if (recipes.length === 0) {
            container.innerHTML = `
                <div class="info-message">
                    <h4>No Recipes Found</h4>
                    <p>No recipes available for this vegetable. Please try another vegetable.</p>
                </div>
            `;
            return;
        }
        
        // Group by category
        const categories = {};
        recipes.forEach(recipe => {
            if (!categories[recipe.category]) {
                categories[recipe.category] = [];
            }
            categories[recipe.category].push(recipe);
        });
        
        // Sort categories to show sweets/shakes at the end
        const sortedCategories = Object.entries(categories).sort(([catA], [catB]) => {
            const aKey = catA.toLowerCase();
            const bKey = catB.toLowerCase();
            const isSweetA = aKey.includes('sweet') || aKey.includes('dessert') || aKey.includes('shake') || aKey.includes('shakes');
            const isSweetB = bKey.includes('sweet') || bKey.includes('dessert') || bKey.includes('shake') || bKey.includes('shakes');
            if (isSweetA && !isSweetB) return 1;
            if (isSweetB && !isSweetA) return -1;
            return 0;
        });
        
        sortedCategories.forEach(([category, categoryRecipes]) => {
            const categoryDiv = document.createElement('div');
            const lower = category.toLowerCase();
            const isSweetCategory = lower.includes('sweet') || lower.includes('dessert') || lower.includes('shake') || lower.includes('shakes');
            
            categoryDiv.className = `recipe-category ${isSweetCategory ? 'sweets-category' : ''}`;
            categoryDiv.innerHTML = `<h4>${isSweetCategory ? '🍰 ' : '🍳 '}${category}</h4>`;
            
            categoryRecipes.forEach(recipe => {
                const recipeItem = document.createElement('div');
                recipeItem.className = `recipe-item ${isSweetCategory ? 'sweet-item' : ''}`;
                
                // Create time display in blue div
                const timeDisplay = recipe.estimated_time ? `
                    <div class="time-display">
                        <div class="time-badge total-time">⏱️ ${recipe.estimated_time.total} min</div>
                        <div class="time-details">
                            <div class="time-detail">
                                <span class="time-label">Prep:</span>
                                <span class="time-value">${recipe.estimated_time.preparation} min</span>
                            </div>
                            <div class="time-detail">
                                <span class="time-label">Cook:</span>
                                <span class="time-value">${recipe.estimated_time.cooking} min</span>
                            </div>
                        </div>
                    </div>
                ` : '<div class="time-display">⏱️ Time not available</div>';
                
                recipeItem.innerHTML = `
                    <div class="recipe-item-content">
                        <div class="recipe-name-section">
                            <div class="recipe-item-name">${recipe.name}</div>
                            <div class="recipe-item-category">${recipe.category}</div>
                        </div>
                        ${timeDisplay}
                    </div>
                `;
                recipeItem.addEventListener('click', () => this.getRecipeDetails(recipe.name));
                categoryDiv.appendChild(recipeItem);
            });
            
            container.appendChild(categoryDiv);
        });
        
        document.getElementById('recipes-section').style.display = 'block';
    }

    async getRecipeDetails(recipeName) {
        this.showLoading();
        
        try {
            const response = await fetch(`/recipe_details?recipe=${encodeURIComponent(recipeName)}&servings=${this.currentServings}`);
            const data = await response.json();
            
            if (data.success) {
                this.currentRecipeDetails = data;
                this.displayRecipeDetails(data);
            } else {
                alert('Error: ' + data.error);
            }
        } catch (error) {
            alert('Error fetching recipe details: ' + error.message);
        } finally {
            this.hideLoading();
        }
    }

    updateServingSize() {
        const servingSize = document.getElementById('serving-size').value;
        this.currentServings = parseInt(servingSize);
        
        // Update servings display
        document.getElementById('current-serving').textContent = this.currentServings;
        
        if (!this.currentRecipeDetails || !this.currentRecipeDetails.sections) {
            return;
        }
        
        const ingredientsContent = document.getElementById('ingredients-content');
        const originalServings = this.currentRecipeDetails.servings || 2;
        const ratio = this.currentServings / originalServings;
        
        // Scale ingredients
        ingredientsContent.innerHTML = '';
        this.currentRecipeDetails.sections.ingredients.forEach(ingredient => {
            const li = document.createElement('li');
            const scaled = this.scaleIngredientText(ingredient, ratio);
            
            li.innerHTML = `
                <span class="ingredient-checkbox">☐</span>
                <span class="ingredient-text">${scaled}</span>
            `;
            li.addEventListener('click', function() {
                const checkbox = this.querySelector('.ingredient-checkbox');
                checkbox.textContent = checkbox.textContent === '☐' ? '✅' : '☐';
            });
            ingredientsContent.appendChild(li);
        });

        // Update time estimates slightly based on servings
        this.updateTimeEstimates(ratio);
    }

    scaleIngredientText(ingredient, ratio) {
        // Common measurement units including regional ones
        const units = /\b(g|gram|kg|ml|cup|tbsp|tsp|tablespoon|teaspoon|pound|lb|oz|ounce|pieces?|cloves?|bunch|pinch|handful|slice)s?\b/i;
        
        // Match patterns like: "2 cups" or "1/2 tsp" or "2.5 kg" or just "2" at start
        const quantityPattern = /^(\d+\/\d+|\d*\.?\d+)[ -]*/;
        
        let quantity = null;
        let unit = null;
        let rest = ingredient;

        // First try to match quantity at start
        const quantityMatch = ingredient.match(quantityPattern);
        if (quantityMatch) {
            let numStr = quantityMatch[1];
            // Handle fractions
            if (numStr.includes('/')) {
                const [num, den] = numStr.split('/').map(Number);
                quantity = num / den;
            } else {
                quantity = parseFloat(numStr);
            }
            rest = ingredient.slice(quantityMatch[0].length);
            
            // Look for unit after quantity
            const unitMatch = rest.match(units);
            if (unitMatch) {
                unit = unitMatch[1];
                rest = rest.slice(unitMatch[0].length);
            }
        }
        
        if (quantity !== null && !isNaN(quantity)) {
            const scaledQty = quantity * ratio;
            let formattedQty;
            
            // Format the scaled quantity nicely
            if (scaledQty < 0.1) {
                formattedQty = scaledQty.toFixed(2);
            } else if (scaledQty < 1) {
                // Convert to fractions for small quantities
                if (scaledQty >= 0.75) formattedQty = "¾";
                else if (scaledQty >= 0.67) formattedQty = "⅔";
                else if (scaledQty >= 0.5) formattedQty = "½";
                else if (scaledQty >= 0.33) formattedQty = "⅓";
                else if (scaledQty >= 0.25) formattedQty = "¼";
                else formattedQty = scaledQty.toFixed(1);
            } else {
                formattedQty = Math.round(scaledQty * 2) / 2; // Round to nearest 0.5
                if (formattedQty === Math.floor(formattedQty)) {
                    formattedQty = formattedQty.toString(); // Remove .0
                }
            }
            
            return `${formattedQty}${unit ? ' ' + unit : ''}${rest}`;
        }
        
        return ingredient; // return unchanged if no quantity found
    }

    updateTimeEstimates(ratio) {
        const timeContent = document.getElementById('time-content');
        if (!this.currentRecipeDetails.sections.estimated_time) return;
        
        const originalTime = this.currentRecipeDetails.sections.estimated_time;
        const scaledTime = {};
        
        // Scale preparation and cooking times (but not linearly)
        Object.entries(originalTime).forEach(([key, value]) => {
            if (key.toLowerCase().includes('preparation')) {
                // Prep time scales with square root of ratio (economy of scale)
                scaledTime[key] = Math.round(value * Math.sqrt(ratio));
            } else if (key.toLowerCase().includes('cooking')) {
                // Cooking time scales with cube root of ratio
                scaledTime[key] = Math.round(value * Math.cbrt(ratio));
            } else if (key.toLowerCase().includes('total')) {
                // Total is sum of prep and cook
                const prep = scaledTime.Preparation || originalTime.Preparation || 0;
                const cook = scaledTime.Cooking || originalTime.Cooking || 0;
                scaledTime[key] = prep + cook;
            } else {
                scaledTime[key] = value;
            }
        });
        
        // Update time display
        timeContent.innerHTML = `
            <div class="time-grid">
                ${Object.entries(scaledTime).map(([key, value]) => `
                    <div class="time-card">
                        <div class="time-value">${value}</div>
                        <div class="time-label">${key}</div>
                        <div class="time-unit">minutes</div>
                    </div>
                `).join('')}
            </div>
            <p style="text-align: center; margin-top: 15px; color: #666; font-size: 0.9em;">
                Time estimates adjusted for ${this.currentServings} servings
            </p>
        `;
    }

    displayRecipeDetails(data) {
        document.getElementById('recipe-details-title').textContent = data.recipe_name;
        document.getElementById('current-serving').textContent = data.servings || this.currentServings;
        
        // Set serving size selector
        document.getElementById('serving-size').value = data.servings || this.currentServings;
        this.currentServings = data.servings || this.currentServings;
        
        // About tab
        const aboutContent = document.getElementById('about-content');
        aboutContent.innerHTML = `
            <div class="about-recipe">
                <h3>About ${data.recipe_name}</h3>
                <p>This authentic recipe brings together fresh ingredients and traditional cooking techniques to create a delicious dish that's perfect for ${data.servings || this.currentServings} people. Follow the steps below to create a wonderful culinary experience!</p>
                
                <div class="recipe-highlights">
                    <div class="highlight-item">
                        <span class="highlight-icon">⭐</span>
                        <span>Authentic Recipe</span>
                    </div>
                    <div class="highlight-item">
                        <span class="highlight-icon">🌱</span>
                        <span>Fresh Ingredients</span>
                    </div>
                    <div class="highlight-item">
                        <span class="highlight-icon">👨‍🍳</span>
                        <span>Chef Recommended</span>
                    </div>
                    <div class="highlight-item">
                        <span class="highlight-icon">⏱️</span>
                        <span>Perfect Timing</span>
                    </div>
                </div>
            </div>
        `;
        
        // Ingredients tab
        const ingredientsContent = document.getElementById('ingredients-content');
        ingredientsContent.innerHTML = '';
        if (data.sections.ingredients && data.sections.ingredients.length > 0) {
            data.sections.ingredients.forEach(ingredient => {
                const li = document.createElement('li');
                li.innerHTML = `
                    <span class="ingredient-checkbox">☐</span>
                    <span class="ingredient-text">${ingredient}</span>
                `;
                li.addEventListener('click', function() {
                    const checkbox = this.querySelector('.ingredient-checkbox');
                    checkbox.textContent = checkbox.textContent === '☐' ? '✅' : '☐';
                });
                ingredientsContent.appendChild(li);
            });
        } else {
            ingredientsContent.innerHTML = '<p>No ingredients information available.</p>';
        }
        
        // Procedure tab
        const procedureContent = document.getElementById('procedure-content');
        procedureContent.innerHTML = '';
        if (data.sections.procedure && data.sections.procedure.length > 0) {
            data.sections.procedure.forEach((step, index) => {
                const li = document.createElement('li');
                li.innerHTML = `
                    <div class="step-header">
                        <strong>Step ${index + 1}</strong>
                        ${step[1] ? `<span class="time-badge">${step[1]} min</span>` : ''}
                    </div>
                    <div class="step-text">${step[0]}</div>
                `;
                procedureContent.appendChild(li);
            });
        } else {
            procedureContent.innerHTML = '<p>No procedure information available.</p>';
        }
        
        // Tips tab
        const prepTipsContent = document.getElementById('prep-tips-content');
        const finalTipsContent = document.getElementById('final-tips-content');
        
        prepTipsContent.innerHTML = '';
        if (data.sections.preparation_tips && data.sections.preparation_tips.length > 0) {
            data.sections.preparation_tips.forEach(tip => {
                const p = document.createElement('p');
                p.innerHTML = `✨ ${tip}`;
                prepTipsContent.appendChild(p);
            });
        } else {
            prepTipsContent.innerHTML = '<p>No preparation tips available.</p>';
        }
        
        finalTipsContent.innerHTML = '';
        if (data.sections.final_tips && data.sections.final_tips.length > 0) {
            data.sections.final_tips.forEach(tip => {
                const p = document.createElement('p');
                p.innerHTML = `🌟 ${tip}`;
                finalTipsContent.appendChild(p);
            });
        } else {
            finalTipsContent.innerHTML = '<p>No final tips available.</p>';
        }
        
        // Health tab
        const healthBenefitsContent = document.getElementById('health-benefits-content');
        const healthConsiderationsContent = document.getElementById('health-considerations-content');
        
        healthBenefitsContent.innerHTML = '';
        if (data.sections.health_benefits && data.sections.health_benefits.length > 0) {
            data.sections.health_benefits.forEach(benefit => {
                const p = document.createElement('p');
                p.innerHTML = `💚 ${benefit}`;
                healthBenefitsContent.appendChild(p);
            });
        } else {
            healthBenefitsContent.innerHTML = '<p>No specific health benefits information available.</p>';
        }
        
        healthConsiderationsContent.innerHTML = '';
        if (data.sections.health_considerations && data.sections.health_considerations.length > 0) {
            data.sections.health_considerations.forEach(consideration => {
                const p = document.createElement('p');
                p.innerHTML = `⚠️ ${consideration}`;
                healthConsiderationsContent.appendChild(p);
            });
        } else {
            healthConsiderationsContent.innerHTML = '<p>No specific health considerations available.</p>';
        }
        
        // Time tab
        const timeContent = document.getElementById('time-content');
        timeContent.innerHTML = '';
        
        if (data.sections.estimated_time && Object.keys(data.sections.estimated_time).length > 0) {
            const timeGrid = document.createElement('div');
            timeGrid.className = 'time-grid';
            
            Object.entries(data.sections.estimated_time).forEach(([key, value]) => {
                const timeCard = document.createElement('div');
                timeCard.className = 'time-card';
                timeCard.innerHTML = `
                    <div class="time-value">${value}</div>
                    <div class="time-label">${key}</div>
                    <div class="time-unit">minutes</div>
                `;
                timeGrid.appendChild(timeCard);
            });
            timeContent.appendChild(timeGrid);
        } else {
            timeContent.innerHTML = '<p>No time estimation available.</p>';
        }
        
        document.getElementById('recipe-details-section').style.display = 'block';
        this.switchTab('about');
        
        // Add CSS for new elements
        this.addDynamicStyles();
    }

    addDynamicStyles() {
        if (!document.getElementById('dynamic-styles')) {
            const style = document.createElement('style');
            style.id = 'dynamic-styles';
            style.textContent = `
                .about-recipe {
                    line-height: 1.6;
                }
                
                .recipe-highlights {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
                    gap: 15px;
                    margin: 20px 0;
                }
                
                .highlight-item {
                    display: flex;
                    align-items: center;
                    gap: 10px;
                    padding: 12px;
                    background: rgba(255,255,255,0.1);
                    border-radius: 10px;
                    border-left: 3px solid var(--primary);
                }
                
                .highlight-icon {
                    font-size: 1.2em;
                }
                
                .ingredient-checkbox {
                    margin-right: 10px;
                    cursor: pointer;
                    font-size: 1.1em;
                }
                
                .ingredient-text {
                    cursor: pointer;
                }
                
                .step-header {
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    margin-bottom: 8px;
                    flex-wrap: wrap;
                    gap: 10px;
                }
                
                .step-text {
                    color: var(--text-secondary);
                    line-height: 1.5;
                }
                
                .time-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
                    gap: 20px;
                }
                
                .time-card {
                    background: linear-gradient(135deg, var(--primary), var(--primary-dark));
                    padding: 25px 15px;
                    border-radius: 15px;
                    text-align: center;
                    color: white;
                    box-shadow: 0 5px 15px rgba(231, 76, 60, 0.3);
                }
                
                .time-value {
                    font-size: 2.5em;
                    font-weight: bold;
                    margin-bottom: 5px;
                }
                
                .time-label {
                    font-size: 1em;
                    opacity: 0.9;
                    margin-bottom: 5px;
                }
                
                .time-unit {
                    font-size: 0.9em;
                    opacity: 0.7;
                }

                .serving-selector {
                    display: flex;
                    align-items: center;
                    gap: 15px;
                    background: var(--card-bg);
                    padding: 15px;
                    border-radius: 10px;
                    border: 1px solid var(--border);
                }

                .serving-selector label {
                    font-weight: 600;
                    color: var(--text);
                }

                .serving-selector select {
                    background: var(--dark);
                    color: var(--text);
                    border: 1px solid var(--border);
                    padding: 8px 12px;
                    border-radius: 5px;
                    font-size: 1em;
                }

                .serving-info {
                    background: rgba(52, 152, 219, 0.1);
                    padding: 10px 15px;
                    border-radius: 8px;
                    margin-bottom: 15px;
                    border-left: 4px solid var(--secondary);
                }

                .health-grid-details {
                    display: grid;
                    grid-template-columns: 1fr 1fr;
                    gap: 25px;
                }

                .health-section {
                    background: var(--card-bg);
                    padding: 20px;
                    border-radius: 12px;
                    border: 1px solid var(--border);
                }

                .health-section h4 {
                    color: var(--primary);
                    margin-bottom: 15px;
                    font-size: 1.2em;
                }

                .tips-grid {
                    display: grid;
                    grid-template-columns: 1fr 1fr;
                    gap: 25px;
                }

                .tip-section {
                    background: var(--card-bg);
                    padding: 20px;
                    border-radius: 12px;
                    border: 1px solid var(--border);
                }

                .tip-section h4 {
                    color: var(--primary);
                    margin-bottom: 15px;
                    font-size: 1.2em;
                }

                @media (max-width: 768px) {
                    .health-grid-details {
                        grid-template-columns: 1fr;
                    }
                    
                    .tips-grid {
                        grid-template-columns: 1fr;
                    }
                    
                    .serving-selector {
                        flex-direction: column;
                        align-items: stretch;
                    }
                }
            `;
            document.head.appendChild(style);
        }
    }

    switchTab(tabName) {
        // Hide all tabs
        document.querySelectorAll('.tab-pane').forEach(tab => {
            tab.classList.remove('active');
        });
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.classList.remove('active');
        });
        
        // Show selected tab
        document.getElementById(`${tabName}-tab`).classList.add('active');
        document.querySelector(`[data-tab="${tabName}"]`).classList.add('active');
    }

    showLoading() {
        document.getElementById('loading').style.display = 'flex';
    }

    hideLoading() {
        document.getElementById('loading').style.display = 'none';
    }
}

// Initialize the app when page loads
document.addEventListener('DOMContentLoaded', () => {
    new MasterChefApp();
});