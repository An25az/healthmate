package com.alikhan.healthmate

import androidx.appcompat.app.AppCompatActivity
import android.content.Intent
import android.os.Bundle
import android.widget.ImageView

class MainActivity5 : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main5)

        // Find the ImageView by its ID
        val skip1image = findViewById<ImageView>(R.id.skip1image)

        // Set an onClickListener to navigate to MainActivity6
        skip1image.setOnClickListener {
            // Create an intent to start MainActivity6
            val intent = Intent(this, MainActivity6::class.java)
            startActivity(intent)
        }
    }
}
